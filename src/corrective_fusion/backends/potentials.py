from __future__ import annotations

from pathlib import Path
import time

import numpy as np

from .xtb import GFN2Energy, XTBPotential

EV_TO_KCAL_MOL = 23.06054783061903


def _local_file(path):
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"需要显式本地权重，不自动下载或替换模型: {path}")
    return path


class MACEPotential:
    member_count = 1
    def __init__(self, path, atomic_numbers, device="cpu", name="mace", max_batch_size=256):
        self.path = _local_file(path)
        import torch
        from mace.calculators import MACECalculator

        self.atomic_numbers = np.asarray(atomic_numbers, dtype=int)
        self.n_atoms = len(self.atomic_numbers)
        self.name, self.events = name, []
        self.device = str(device)
        self.max_batch_size = max(1, int(max_batch_size))
        start = time.perf_counter()
        previous_dtype = torch.get_default_dtype()
        try:
            self.calculator = MACECalculator(model_paths=str(self.path), device=device, default_dtype="float64")
        finally:
            torch.set_default_dtype(previous_dtype)
        self._init_batched_models()
        self.events.append({"kind": "source_load", "source": name, "wall_seconds": time.perf_counter() - start})

    def _init_batched_models(self):
        import torch

        models = getattr(self.calculator, "models", None)
        if not models:
            self._batched_models = None
            return
        from mace.tools import utils

        self._torch_device = torch.device(self.device)
        self._torch_dtype = torch.float64
        self._batched_models = [model.to(device=self._torch_device, dtype=self._torch_dtype).eval() for model in models]
        first = self._batched_models[0]
        self._r_max = float(first.r_max)
        self._energy_scale = float(getattr(self.calculator, "energy_units_to_eV", 1.0)) * EV_TO_KCAL_MOL
        z_table = utils.AtomicNumberTable([int(z) for z in first.atomic_numbers])
        node_attrs = torch.zeros((self.n_atoms, len(z_table)), dtype=self._torch_dtype, device=self._torch_device)
        for i, z in enumerate(self.atomic_numbers):
            node_attrs[i, z_table.z_to_index(int(z))] = 1.0
        self._node_attrs = node_attrs
        self._eye_mask = torch.eye(self.n_atoms, dtype=torch.bool, device=self._torch_device).unsqueeze(0)

    def _eval_batched_chunk(self, coords_chunk, forces=False):
        import torch

        batch_size, n_atoms, _ = coords_chunk.shape
        pos_detached = coords_chunk.detach().to(device=self._torch_device, dtype=self._torch_dtype)
        diff = pos_detached.unsqueeze(2) - pos_detached.unsqueeze(1)
        dist2 = (diff * diff).sum(-1)
        mask = (dist2 <= (self._r_max * self._r_max)) & (~self._eye_mask)
        b_idx, src, dst = torch.nonzero(mask, as_tuple=True)
        offsets = b_idx * n_atoms
        edge_index = torch.stack([src + offsets, dst + offsets], dim=0)
        n_edges = edge_index.shape[1]
        base_batch = {
            "node_attrs": self._node_attrs.unsqueeze(0).expand(batch_size, n_atoms, -1).reshape(batch_size * n_atoms, -1),
            "edge_index": edge_index,
            "shifts": torch.zeros((n_edges, 3), dtype=self._torch_dtype, device=self._torch_device),
            "unit_shifts": torch.zeros((n_edges, 3), dtype=self._torch_dtype, device=self._torch_device),
            "batch": torch.arange(batch_size, device=self._torch_device, dtype=torch.long).repeat_interleave(n_atoms),
            "ptr": torch.arange(0, (batch_size + 1) * n_atoms, n_atoms, device=self._torch_device, dtype=torch.long),
            "cell": torch.zeros((batch_size * 3, 3), dtype=self._torch_dtype, device=self._torch_device),
            "head": torch.zeros(batch_size, device=self._torch_device, dtype=torch.long),
        }
        total_energy = None
        total_grad = None
        context = torch.enable_grad() if forces else torch.no_grad()
        with context:
            positions_flat = pos_detached.reshape(batch_size * n_atoms, 3).clone()
            if forces:
                positions_flat.requires_grad_(True)
            batch_dict = {"positions": positions_flat, **base_batch}
            for model in self._batched_models:
                out = model(batch_dict, compute_force=forces)
                energy = out["energy"].detach().reshape(batch_size)
                total_energy = energy if total_energy is None else total_energy + energy
                if forces:
                    grad = -out["forces"].detach().reshape(batch_size, n_atoms, 3)
                    total_grad = grad if total_grad is None else total_grad + grad
        scale = self._energy_scale / len(self._batched_models)
        energies = total_energy * scale
        gradients = total_grad * scale if forces else None
        return energies, gradients

    def _compute_batched_tensor(self, xyz_tensor, forces=False):
        import torch

        n_points = int(xyz_tensor.shape[0])
        self.last_geometry_costs = []
        if n_points == 0:
            empty_e = torch.empty((0,), dtype=self._torch_dtype, device=self._torch_device)
            empty_g = torch.empty((0, self.n_atoms, 3), dtype=self._torch_dtype, device=self._torch_device) if forces else None
            self.events.append({"kind": "source", "source": self.name, "member_calls": 0,
                                "requested_points": 0, "status": "completed", "wall_seconds": 0.0})
            return empty_e, empty_g

        energies_chunks, gradients_chunks, attempted = [], [], 0
        start = time.perf_counter()
        status = "failed"
        try:
            offset = 0
            chunk_limit = self.max_batch_size
            while offset < n_points:
                size = min(chunk_limit, n_points - offset)
                chunk = xyz_tensor[offset:offset + size]
                if self._torch_device.type == "cuda":
                    torch.cuda.synchronize(self._torch_device)
                chunk_start, chunk_cpu = time.perf_counter(), time.process_time()
                try:
                    chunk_e, chunk_g = self._eval_batched_chunk(chunk, forces=forces)
                except torch.cuda.OutOfMemoryError:
                    if size <= 1:
                        raise
                    torch.cuda.empty_cache()
                    chunk_limit = max(1, size // 2)
                    self.max_batch_size = min(self.max_batch_size, chunk_limit)
                    continue
                if self._torch_device.type == "cuda":
                    torch.cuda.synchronize(self._torch_device)
                chunk_wall = time.perf_counter() - chunk_start
                chunk_cpu_elapsed = time.process_time() - chunk_cpu
                attempted += size
                energies_chunks.append(chunk_e)
                if forces:
                    gradients_chunks.append(chunk_g)
                per_wall, per_cpu = chunk_wall / size, chunk_cpu_elapsed / size
                self.last_geometry_costs.extend(
                    {"wall_seconds": per_wall, "cpu_seconds": per_cpu, "member_calls": 1} for _ in range(size)
                )
                offset += size
            energies = torch.cat(energies_chunks, dim=0)
            gradients = torch.cat(gradients_chunks, dim=0) if forces else None
            if not torch.isfinite(energies).all() or (forces and not torch.isfinite(gradients).all()):
                raise FloatingPointError(f"{self.name} 返回非有限能量或力")
            status = "completed"
        finally:
            self.events.append({"kind": "source", "source": self.name, "member_calls": attempted,
                                "requested_points": n_points, "status": status,
                                "wall_seconds": time.perf_counter() - start})
        return energies, gradients

    def _compute(self, xyz, forces=False):
        import torch

        xyz = np.asarray(xyz, dtype=np.float64).reshape(-1, self.n_atoms, 3)
        if self._batched_models is not None:
            xyz_tensor = torch.as_tensor(xyz, dtype=self._torch_dtype, device=self._torch_device)
            energies_t, gradients_t = self._compute_batched_tensor(xyz_tensor, forces=forces)
            energies = energies_t.detach().cpu().numpy()
            gradients = gradients_t.detach().cpu().numpy() if forces else np.empty((0, self.n_atoms, 3), dtype=np.float64)
            return energies, gradients

        from ase import Atoms

        energies, gradients, attempted = [], [], 0
        self.last_geometry_costs = []
        start = time.perf_counter()
        status = "failed"
        try:
            for positions in xyz:
                point_start, point_cpu = time.perf_counter(), time.process_time()
                atoms = Atoms(numbers=self.atomic_numbers, positions=positions)
                atoms.calc = self.calculator
                attempted += 1
                with torch.enable_grad():
                    energies.append(atoms.get_potential_energy() * EV_TO_KCAL_MOL)
                    if forces:
                        gradients.append(-atoms.get_forces() * EV_TO_KCAL_MOL)
                self.last_geometry_costs.append({"wall_seconds": time.perf_counter() - point_start,
                    "cpu_seconds": time.process_time() - point_cpu, "member_calls": 1})
            if not np.isfinite(energies).all() or (forces and not np.isfinite(gradients).all()):
                raise FloatingPointError(f"{self.name} 返回非有限能量或力")
            status = "completed"
        finally:
            self.events.append({"kind": "source", "source": self.name, "member_calls": attempted,
                                "requested_points": len(xyz), "status": status,
                                "wall_seconds": time.perf_counter() - start})
        return np.asarray(energies), np.asarray(gradients)

    def evaluate(self, xyz):
        return self._compute(xyz)[0]

    def evaluate_with_cost(self, xyz):
        values = self.evaluate(xyz)
        return values, list(self.last_geometry_costs)

    def gradient(self, xyz):
        return self._compute(xyz, forces=True)[1]

    def energy_torch(self, xyz):

        import torch

        backend = self

        class Energy(torch.autograd.Function):
            @staticmethod
            def forward(ctx, value):
                need_forces = bool(ctx.needs_input_grad[0])
                if backend._batched_models is not None:
                    energy_t, derivative_t = backend._compute_batched_tensor(value.detach(), forces=need_forces)
                    if need_forces:
                        ctx.save_for_backward(derivative_t.to(dtype=value.dtype, device=value.device))
                    return energy_t.to(dtype=value.dtype, device=value.device)
                energy, derivative = backend._compute(value.detach().cpu().numpy(), forces=need_forces)
                if need_forces:
                    ctx.save_for_backward(torch.as_tensor(derivative, dtype=value.dtype, device=value.device))
                return torch.as_tensor(energy, dtype=value.dtype, device=value.device)

            @staticmethod
            def backward(ctx, output_gradient):
                (derivative,) = ctx.saved_tensors
                return output_gradient[:, None, None] * derivative

        return Energy.apply(xyz)


class AIMNet2Mean:


    member_count = 4

    def __init__(self, paths, atomic_numbers, device="cpu", release="original-wb97m-d3", max_batch_size=512):
        if release != "original-wb97m-d3" or len(paths) != 4:
            raise ValueError("需要原 AIMNet2 ωB97M-D3 四个成员，不能用模型别名或单成员")
        self.paths = [_local_file(path) for path in paths]
        if len(set(self.paths)) != 4:
            raise ValueError("四个 AIMNet2 成员路径必须互不相同")
        from aimnet.calculators import AIMNet2Calculator

        self.atomic_numbers = np.asarray(atomic_numbers, dtype=int)
        self.n_atoms = len(self.atomic_numbers)
        self.device = str(device)
        self.max_batch_size = max(1, int(max_batch_size))
        self.events, self.calculators = [], []
        for path in self.paths:
            if path.suffix != ".jpt":
                raise ValueError("本接口要求原版 .jpt；新版别名或新格式须先核验来源")
            start = time.perf_counter()
            calculator = _load_aimnet_legacy(AIMNet2Calculator, path, device)
            if getattr(calculator, "has_external_dftd3", False):
                raise ValueError("原模型已含色散，不允许另加 D3")
            self.calculators.append(calculator)
            self.events.append({"kind": "source_load", "source": "aimnet2-mean", "member": len(self.calculators) - 1,
                                "wall_seconds": time.perf_counter() - start})

    def _compute(self, xyz, forces=False):
        import torch

        xyz = np.asarray(xyz, dtype=np.float64).reshape(-1, self.n_atoms, 3)
        n_points = len(xyz)
        energy, gradients = np.zeros(n_points, dtype=np.float64), np.zeros_like(xyz)
        self.last_geometry_costs = [{"wall_seconds": 0.0, "cpu_seconds": 0.0, "member_calls": 0}
                                    for _ in range(n_points)]
        if n_points == 0:
            for member in range(len(self.calculators)):
                self.events.append({"kind": "source", "source": "aimnet2-mean", "member": member,
                                    "member_calls": 0, "requested_points": 0, "status": "completed", "wall_seconds": 0.0})
            return energy, gradients

        torch_device = torch.device(self.device)
        numbers_1d = torch.as_tensor(self.atomic_numbers, dtype=torch.long, device=torch_device)
        for member, calculator in enumerate(self.calculators):
            started, attempted, status = time.perf_counter(), 0, "failed"
            model_dtype = torch.float64
            model = getattr(calculator, "model", None)
            if model is not None:
                first_param = next(iter(model.parameters()), None)
                if first_param is not None and first_param.dtype.is_floating_point:
                    model_dtype = first_param.dtype
            try:
                offset = 0
                chunk_limit = self.max_batch_size
                while offset < n_points:
                    size = min(chunk_limit, n_points - offset)
                    if torch_device.type == "cuda":
                        torch.cuda.synchronize(torch_device)
                    chunk_start, chunk_cpu = time.perf_counter(), time.process_time()
                    context = torch.enable_grad() if forces else torch.no_grad()
                    try:
                        with context:
                            if size == 1:
                                result = calculator({"coord": xyz[offset], "numbers": self.atomic_numbers, "charge": 0.}, forces=forces)
                            else:
                                coord_t = torch.as_tensor(xyz[offset:offset + size], dtype=model_dtype, device=torch_device)
                                nums_t = numbers_1d.unsqueeze(0).expand(size, -1).contiguous()
                                chg_t = torch.zeros(size, dtype=model_dtype, device=torch_device)
                                result = calculator({"coord": coord_t, "numbers": nums_t, "charge": chg_t}, forces=forces)
                    except torch.cuda.OutOfMemoryError:
                        if size <= 1:
                            raise
                        torch.cuda.empty_cache()
                        chunk_limit = max(1, size // 2)
                        self.max_batch_size = min(self.max_batch_size, chunk_limit)
                        continue
                    if torch_device.type == "cuda":
                        torch.cuda.synchronize(torch_device)
                    chunk_wall = time.perf_counter() - chunk_start
                    chunk_cpu_elapsed = time.process_time() - chunk_cpu
                    attempted += size
                    e_vals = result["energy"].detach().cpu().numpy().astype(np.float64).reshape(size)
                    energy[offset:offset + size] += e_vals * EV_TO_KCAL_MOL / 4
                    if forces:
                        f_vals = result["forces"].detach().cpu().numpy().astype(np.float64).reshape(size, self.n_atoms, 3)
                        gradients[offset:offset + size] -= f_vals * EV_TO_KCAL_MOL / 4
                    per_wall, per_cpu = chunk_wall / size, chunk_cpu_elapsed / size
                    for i in range(offset, offset + size):
                        self.last_geometry_costs[i]["wall_seconds"] += per_wall
                        self.last_geometry_costs[i]["cpu_seconds"] += per_cpu
                        self.last_geometry_costs[i]["member_calls"] += 1
                    offset += size
                status = "completed"
            finally:
                self.events.append({"kind": "source", "source": "aimnet2-mean", "member": member,
                                    "member_calls": attempted, "requested_points": n_points, "status": status,
                                    "wall_seconds": time.perf_counter() - started})
        if not np.isfinite(energy).all() or not np.isfinite(gradients).all():
            raise FloatingPointError("AIMNet2 四成员平均非有限")
        return energy, gradients

    def evaluate(self, xyz):
        return self._compute(xyz)[0]

    def evaluate_with_cost(self, xyz):
        values = self.evaluate(xyz)
        return values, list(self.last_geometry_costs)

    def gradient(self, xyz):
        return self._compute(xyz, forces=True)[1]


def _load_aimnet_legacy(calculator_class, path, device):

    import torch

    if hasattr(calculator_class, "from_legacy_jit"):
        return calculator_class.from_legacy_jit(str(path), device=device)

    model = torch.jit.load(str(path), map_location=device).eval()
    calculator = calculator_class(model)
    calculator.device = str(device)
    calculator.model = calculator.model.to(device).eval()
    return calculator


class SourcePanel:
    names = ("off23-large", "off23-medium", "aimnet2-mean", "off24-medium")

    def __init__(self, manifest, atomic_numbers, device="cpu"):
        expected = {"off24-medium": ("MACE-OFF24", "medium"),
                    "off23-medium": ("MACE-OFF23", "medium"),
                    "off23-large": ("MACE-OFF23", "large")}
        sources = {}
        for name, identity in expected.items():
            item = manifest[name]
            if (item["release"], item["size"]) != identity:
                raise ValueError(f"来源身份不一致: {name}")
            sources[name] = MACEPotential(item["path"], atomic_numbers, device, name)
        item = manifest["aimnet2-mean"]
        sources["aimnet2-mean"] = AIMNet2Mean(item["paths"], atomic_numbers, device, item["release"])
        self.sources = [sources[name] for name in self.names]

    def by_name(self, name):
        return self.sources[self.names.index(name)]

    def evaluate(self, xyz):
        return np.stack([source.evaluate(xyz) for source in self.sources], axis=1)

    @property
    def events(self):
        return [event for source in self.sources for event in source.events]
