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
    def __init__(self, path, atomic_numbers, device="cpu", name="mace"):
        self.path = _local_file(path)
        from mace.calculators import MACECalculator

        self.atomic_numbers = np.asarray(atomic_numbers, dtype=int)
        self.name, self.events = name, []
        start = time.perf_counter()
        self.calculator = MACECalculator(model_paths=str(self.path), device=device, default_dtype="float64")
        self.events.append({"kind": "source_load", "source": name, "wall_seconds": time.perf_counter() - start})

    def _compute(self, xyz, forces=False):
        from ase import Atoms
        import torch

        xyz = np.asarray(xyz, dtype=np.float64).reshape(-1, len(self.atomic_numbers), 3)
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
                energy, derivative = backend._compute(value.detach().cpu().numpy(), forces=True)
                ctx.save_for_backward(torch.as_tensor(derivative, dtype=value.dtype, device=value.device))
                return torch.as_tensor(energy, dtype=value.dtype, device=value.device)

            @staticmethod
            def backward(ctx, output_gradient):
                (derivative,) = ctx.saved_tensors
                return output_gradient[:, None, None] * derivative

        return Energy.apply(xyz)


class AIMNet2Mean:


    member_count = 4

    def __init__(self, paths, atomic_numbers, device="cpu", release="original-wb97m-d3"):
        if release != "original-wb97m-d3" or len(paths) != 4:
            raise ValueError("需要原 AIMNet2 ωB97M-D3 四个成员，不能用模型别名或单成员")
        self.paths = [_local_file(path) for path in paths]
        if len(set(self.paths)) != 4:
            raise ValueError("四个 AIMNet2 成员路径必须互不相同")
        from aimnet.calculators import AIMNet2Calculator

        self.atomic_numbers = np.asarray(atomic_numbers, dtype=int)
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

        xyz = np.asarray(xyz, dtype=np.float64).reshape(-1, len(self.atomic_numbers), 3)
        energy, gradients = np.zeros(len(xyz)), np.zeros_like(xyz)
        self.last_geometry_costs = [{"wall_seconds": 0.0, "cpu_seconds": 0.0, "member_calls": 0}
                                    for _ in xyz]
        for member, calculator in enumerate(self.calculators):
            started, attempted, status = time.perf_counter(), 0, "failed"
            try:
                for i, positions in enumerate(xyz):
                    point_start, point_cpu = time.perf_counter(), time.process_time()
                    attempted += 1
                    with torch.enable_grad():
                        result = calculator({"coord": positions, "numbers": self.atomic_numbers, "charge": 0.}, forces=forces)
                    energy[i] += float(result["energy"].detach().cpu().reshape(-1)[0]) * EV_TO_KCAL_MOL / 4
                    if forces:
                        gradients[i] -= result["forces"].detach().cpu().numpy().reshape(-1, 3) * EV_TO_KCAL_MOL / 4
                    self.last_geometry_costs[i]["wall_seconds"] += time.perf_counter() - point_start
                    self.last_geometry_costs[i]["cpu_seconds"] += time.process_time() - point_cpu
                    self.last_geometry_costs[i]["member_calls"] += 1
                status = "completed"
            finally:
                self.events.append({"kind": "source", "source": "aimnet2-mean", "member": member,
                                    "member_calls": attempted, "requested_points": len(xyz), "status": status,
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
