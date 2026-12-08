from __future__ import annotations

import copy
from itertools import combinations
from fractions import Fraction
import json
from pathlib import Path

import numpy as np
import torch

from .vendor.boltzgen_internal import CompleteInternalCoordinateTransform


def _angles(xyz, triples):
    a, b, c = np.asarray(triples, dtype=int).T
    u, v = xyz[:, a] - xyz[:, b], xyz[:, c] - xyz[:, b]
    return np.arccos(np.clip(np.sum(u * v, axis=-1) /
                            (np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1)), -1, 1))


def dihedral(xyz, atoms):
    a, b, c, d = atoms
    b0, axis, b2 = xyz[:, a] - xyz[:, b], xyz[:, c] - xyz[:, b], xyz[:, d] - xyz[:, c]
    axis = axis / np.linalg.norm(axis, axis=-1, keepdims=True)
    v = b0 - np.sum(b0 * axis, axis=-1, keepdims=True) * axis
    w = b2 - np.sum(b2 * axis, axis=-1, keepdims=True) * axis
    return np.arctan2(np.sum(np.cross(axis, v) * w, axis=-1), np.sum(v * w, axis=-1))


def build_zmatrix(atomic_numbers, bonds, reference):

    n = len(atomic_numbers)
    neighbors = [[] for _ in range(n)]
    for a, b, *_ in bonds:
        neighbors[a].append(b)
        neighbors[b].append(a)
    if n < 4 or len(bonds) != n - 1:
        raise ValueError("本论文分子域要求至少四原子的连通无环图")
    heavy_centers = [i for i in range(n) if atomic_numbers[i] != 1 and len(neighbors[i]) >= 2]
    center = min(heavy_centers or [i for i in range(n) if len(neighbors[i]) >= 2])
    adjacent = sorted(neighbors[center], key=lambda i: (atomic_numbers[i] == 1, i))
    bases = [center, adjacent[0], adjacent[1]]
    placed, rows = set(bases), []
    while len(placed) < n:
        found = False
        for atom in range(n):
            if atom in placed:
                continue
            parents = sorted(set(neighbors[atom]) & placed)
            for parent in parents:
                angles = sorted((set(neighbors[parent]) & placed) - {atom})
                if not angles:
                    continue
                angle_ref = angles[0]
                candidates = sorted(placed - {parent, angle_ref})

                def area(i):
                    return np.linalg.norm(np.cross(reference[parent] - reference[angle_ref],
                                                   reference[i] - reference[angle_ref]))
                fourth = max(candidates, key=lambda i: (area(i), -i))
                if area(fourth) <= 1e-10:
                    continue
                rows.append([atom, [parent, angle_ref, fourth]])
                placed.add(atom)
                found = True
                break
        if not found:
            raise ValueError("图不连通或参考 Z-matrix 退化")
    return bases, rows


class MolecularDomain:


    def __init__(self, record):
        self.record = json.loads(json.dumps(record))
        self.atomic_numbers = np.asarray(record["atomic_numbers"], dtype=int)
        self.symbols = list(record["symbols"])
        self.reference = np.asarray(record["reference_angstrom"], dtype=np.float64)
        self.n_atoms = len(self.atomic_numbers)
        self.dimension = 3 * self.n_atoms - 6
        if self.reference.shape != (self.n_atoms, 3) or not np.isfinite(self.reference).all():
            raise ValueError("参考几何与原子序不匹配")
        if len(self.symbols) != self.n_atoms or record.get("charge", 0) != 0 or record.get("multiplicity", 1) != 1:
            raise ValueError("物理面板只接受中性单重态及完整原子序")
        if record.get("atom_maps") != list(range(1, self.n_atoms + 1)):
            raise ValueError("必须冻结连续的一基原子映射，不能隐式重排")
        self.bases = list(record["base_atoms"])
        self.z_matrix = [(int(i), list(refs)) for i, refs in record["z_matrix"]]
        all_atoms = self.bases + [row[0] for row in self.z_matrix]
        if sorted(all_atoms) != list(range(self.n_atoms)) or len(self.bases) != 3:
            raise ValueError("Z-matrix 必须覆盖全部原子且只有三个基准原子")

        ref_tensor = torch.as_tensor(self.reference, dtype=torch.float64)
        self.transform = CompleteInternalCoordinateTransform(
            3 * self.n_atoms, self.z_matrix, self.bases, ref_tensor.reshape(1, -1),
            ind_circ_dih=list(range(self.n_atoms - 3)),
            default_std={"bond": 1., "angle": 1., "dih": 1.},
        ).double()
        t = self.transform
        order = t.ic_transform.sorted_z_indices[:, 0].tolist()
        indices = torch.tensor([order.index(i) for i, _ in self.z_matrix])
        self.offset = torch.cat([
            t.mean_b1.reshape(1), t.mean_b2.reshape(1), t.mean_angle.reshape(1),
            torch.stack([t.ic_transform.mean_bonds[indices], t.ic_transform.mean_angles[indices],
                         t.ic_transform.mean_dih[indices]], dim=1).flatten(),
        ])
        self._device_transforms = {torch.device("cpu"): (self.transform, self.offset)}
        self._device_validation_cache = {}
        self.bond_indices = np.array([0, 1] + list(range(3, self.dimension, 3)))
        self.angle_indices = np.array([2] + list(range(4, self.dimension, 3)))
        self.dihedral_indices = np.array(list(range(5, self.dimension, 3)))
        self.periodic = np.zeros(self.dimension, dtype=bool)
        self.periodic[self.dihedral_indices] = True
        self.reference_y = self.from_cartesian(self.reference[None])[0]
        self.lower = np.full(self.dimension, -np.pi)
        self.upper = np.full(self.dimension, np.pi)
        self.lower[self.bond_indices] = .8 * self.reference_y[self.bond_indices]
        self.upper[self.bond_indices] = 1.2 * self.reference_y[self.bond_indices]
        self.lower[self.angle_indices] = np.maximum(self.reference_y[self.angle_indices] - np.pi / 6, np.pi / 12)
        self.upper[self.angle_indices] = np.minimum(self.reference_y[self.angle_indices] + np.pi / 6, 11 * np.pi / 12)
        self.bond_pairs = np.asarray([row[:2] for row in record["bonds"]], dtype=int)
        neighbors = [[] for _ in range(self.n_atoms)]
        for a, b in self.bond_pairs:
            neighbors[a].append(b)
            neighbors[b].append(a)
        self.angle_triples = np.asarray([(a, b, c) for b, ns in enumerate(neighbors)
                                         for a, c in combinations(sorted(ns), 2)], dtype=int)
        lengths = np.linalg.norm(self.reference[self.bond_pairs[:, 0]] - self.reference[self.bond_pairs[:, 1]], axis=-1)
        angles = _angles(self.reference[None], self.angle_triples)[0]
        self.bond_lower, self.bond_upper = .8 * lengths, 1.2 * lengths
        self.angle_lower = np.maximum(angles - np.pi / 6, np.pi / 12)
        self.angle_upper = np.minimum(angles + np.pi / 6, 11 * np.pi / 12)
        self.all_pairs = np.array(list(combinations(range(self.n_atoms), 2)))
        connected = {tuple(sorted(row)) for row in self.bond_pairs}
        self.expected_bonds = np.array([tuple(p) in connected for p in self.all_pairs])
        radii = np.asarray(record["covalent_radii_angstrom"], dtype=np.float64)
        self.connectivity_thresholds = 1.25 * radii[self.all_pairs].sum(axis=1)
        self.torsion = list(record["main_torsion_indices"])
        self.stereo = record.get("carbon_stereocenters", [])
        self.box_volume = float(np.prod(self.upper - self.lower))
        exact_box_volume = _rational_volume(np.column_stack([self.lower, self.upper]))
        rounded_volume = float(exact_box_volume)
        self.box_volume_bounds = (np.nextafter(rounded_volume, 0.), np.nextafter(rounded_volume, np.inf))
        self.interior_boxes = None
        for item in self.stereo:
            if self.atomic_numbers[item["center"]] != 6:
                raise ValueError("禁止对氮或未声明中心施加手性掩码")
            if len(item["neighbors"]) != 4 or item["sign"] not in (-1, 1):
                raise ValueError("碳手性需冻结四邻居顺序及有向体积符号")
        if not self.valid(self.reference_y[None])[0]:
            raise ValueError("冻结参考几何不满足本论文的几何域")

    @classmethod
    def from_dict(cls, record):
        return cls(record)

    @classmethod
    def from_json(cls, path):
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def _transform_for(self, device):
        device = torch.device(device)
        cached = self._device_transforms.get(device)
        if cached is not None:
            return cached
        if device.type == "cpu":
            pair = (self.transform, self.offset)
        else:
            pair = (copy.deepcopy(self.transform).to(device), self.offset.to(device))
        self._device_transforms[device] = pair
        return pair

    def _validation_tensors(self, device, dtype):
        key = (torch.device(device), dtype)
        cached = self._device_validation_cache.get(key)
        if cached is not None:
            return cached
        cached = {
            "non_periodic": torch.as_tensor(~self.periodic, dtype=torch.bool, device=device),
            "lower_np": torch.as_tensor(self.lower[~self.periodic], dtype=dtype, device=device),
            "upper_np": torch.as_tensor(self.upper[~self.periodic], dtype=dtype, device=device),
            "bond_i": torch.as_tensor(self.bond_pairs[:, 0], dtype=torch.long, device=device),
            "bond_j": torch.as_tensor(self.bond_pairs[:, 1], dtype=torch.long, device=device),
            "bond_lower": torch.as_tensor(self.bond_lower, dtype=dtype, device=device),
            "bond_upper": torch.as_tensor(self.bond_upper, dtype=dtype, device=device),
            "ang_a": torch.as_tensor(self.angle_triples[:, 0], dtype=torch.long, device=device),
            "ang_b": torch.as_tensor(self.angle_triples[:, 1], dtype=torch.long, device=device),
            "ang_c": torch.as_tensor(self.angle_triples[:, 2], dtype=torch.long, device=device),
            "angle_lower": torch.as_tensor(self.angle_lower, dtype=dtype, device=device),
            "angle_upper": torch.as_tensor(self.angle_upper, dtype=dtype, device=device),
            "pair_i": torch.as_tensor(self.all_pairs[:, 0], dtype=torch.long, device=device),
            "pair_j": torch.as_tensor(self.all_pairs[:, 1], dtype=torch.long, device=device),
            "thresholds": torch.as_tensor(self.connectivity_thresholds, dtype=dtype, device=device),
            "expected_bonds": torch.as_tensor(self.expected_bonds, dtype=torch.bool, device=device),
        }
        self._device_validation_cache[key] = cached
        return cached

    def to_cartesian_torch(self, y):
        if y.ndim != 2 or y.shape[1] != self.dimension:
            raise ValueError("内坐标必须为 (batch,3N−6)")
        transform, offset = self._transform_for(y.device)
        xyz, _ = transform.inverse(y - offset)
        return xyz.reshape(-1, self.n_atoms, 3)

    def to_cartesian(self, y):
        with torch.no_grad():
            return self.to_cartesian_torch(torch.as_tensor(np.asarray(y), dtype=torch.float64)).cpu().numpy()

    def from_cartesian(self, xyz):
        with torch.no_grad():
            transform, offset = self._transform_for("cpu")
            y, _ = transform(torch.as_tensor(np.asarray(xyz), dtype=torch.float64).reshape(-1, 3 * self.n_atoms))
            y = (y + offset).numpy()
        y[:, self.dihedral_indices] = (y[:, self.dihedral_indices] + np.pi) % (2 * np.pi) - np.pi
        return y

    def log_jacobian_torch(self, y):
        return 2 * torch.log(y[:, self.bond_indices]).sum(dim=1) + torch.log(torch.sin(y[:, self.angle_indices])).sum(dim=1)

    def log_jacobian(self, y):
        y = np.asarray(y, dtype=np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            return 2 * np.log(y[:, self.bond_indices]).sum(axis=1) + np.log(np.sin(y[:, self.angle_indices])).sum(axis=1)

    def valid_cartesian_torch(self, xyz):
        xyz = xyz.reshape(-1, self.n_atoms, 3)
        if len(xyz) == 0:
            return torch.zeros((0,), dtype=torch.bool, device=xyz.device)
        c = self._validation_tensors(xyz.device, xyz.dtype)
        lengths = torch.linalg.norm(xyz[:, c["bond_i"]] - xyz[:, c["bond_j"]], dim=-1)
        u = xyz[:, c["ang_a"]] - xyz[:, c["ang_b"]]
        v = xyz[:, c["ang_c"]] - xyz[:, c["ang_b"]]
        denom = torch.linalg.norm(u, dim=-1) * torch.linalg.norm(v, dim=-1)
        cos_ang = torch.clamp((u * v).sum(dim=-1) / denom, -1.0, 1.0)
        angles = torch.acos(cos_ang)
        distances = torch.linalg.norm(xyz[:, c["pair_i"]] - xyz[:, c["pair_j"]], dim=-1)
        result = (
            torch.isfinite(xyz).all(dim=(1, 2))
            & ((lengths >= c["bond_lower"]) & (lengths <= c["bond_upper"])).all(dim=1)
            & ((angles >= c["angle_lower"]) & (angles <= c["angle_upper"])).all(dim=1)
            & (distances >= 0.65).all(dim=1)
            & ((distances < c["thresholds"]) == c["expected_bonds"]).all(dim=1)
        )
        for item in self.stereo:
            a, b, c_idx, d = item["neighbors"]
            mat = torch.stack([xyz[:, a] - xyz[:, d], xyz[:, b] - xyz[:, d], xyz[:, c_idx] - xyz[:, d]], dim=1)
            volume = torch.linalg.det(mat)
            result = result & (volume * item["sign"] > 0)
        return result

    def valid_torch(self, y):
        c = self._validation_tensors(y.device, y.dtype)
        finite = torch.isfinite(y).all(dim=1)
        within = ((y[:, c["non_periodic"]] >= c["lower_np"]) & (y[:, c["non_periodic"]] <= c["upper_np"])).all(dim=1)
        result = torch.zeros(len(y), dtype=torch.bool, device=y.device)
        rows = finite & within
        if bool(rows.any()):
            with torch.no_grad():
                result[rows] = self.valid_cartesian_torch(self.to_cartesian_torch(y[rows]))
        return result

    def valid_cartesian(self, xyz):
        xyz = np.asarray(xyz, dtype=np.float64).reshape(-1, self.n_atoms, 3)
        lengths = np.linalg.norm(xyz[:, self.bond_pairs[:, 0]] - xyz[:, self.bond_pairs[:, 1]], axis=-1)
        angles = _angles(xyz, self.angle_triples)
        distances = np.linalg.norm(xyz[:, self.all_pairs[:, 0]] - xyz[:, self.all_pairs[:, 1]], axis=-1)
        result = (np.isfinite(xyz).all(axis=(1, 2))
                  & ((lengths >= self.bond_lower) & (lengths <= self.bond_upper)).all(axis=1)
                  & ((angles >= self.angle_lower) & (angles <= self.angle_upper)).all(axis=1)
                  & (distances >= .65).all(axis=1)
                  & ((distances < self.connectivity_thresholds) == self.expected_bonds).all(axis=1))
        for item in self.stereo:
            a, b, c, d = item["neighbors"]
            volume = np.linalg.det(np.stack([xyz[:, a] - xyz[:, d], xyz[:, b] - xyz[:, d], xyz[:, c] - xyz[:, d]], axis=1))
            result &= volume * item["sign"] > 0
        return result

    def valid(self, y):
        y = np.asarray(y, dtype=np.float64)
        finite = np.isfinite(y).all(axis=1)
        within = ((y[:, ~self.periodic] >= self.lower[~self.periodic]) &
                  (y[:, ~self.periodic] <= self.upper[~self.periodic])).all(axis=1)
        result = np.zeros(len(y), dtype=bool)
        rows = finite & within
        if rows.any():
            result[rows] = self.valid_cartesian(self.to_cartesian(y[rows]))
        return result

    def region(self, y):
        phi = dihedral(self.to_cartesian(y), self.torsion)
        return (np.abs(phi) >= np.pi / 2).astype(np.int64)

    def observables(self, y):
        xyz = self.to_cartesian(y)
        result = {"set_dihedral_radian": dihedral(xyz, self.torsion)}
        for index, (donor, hydrogen, acceptor) in enumerate(self.record.get("hydrogen_bond_observables", [])):
            result[f"hbond_{index}_distance_angstrom"] = np.linalg.norm(xyz[:, donor] - xyz[:, acceptor], axis=1)
            result[f"hbond_{index}_angle_radian"] = _angles(xyz, [[donor, hydrogen, acceptor]])[:, 0]
        return result

    def certify_interior_boxes(self, seeds, max_halvings=52):
        certificate = certify_interior_boxes(self, seeds, max_bisections=max_halvings)
        if certificate["status"] == "certified":
            self.interior_boxes = np.asarray(certificate["bounds"], dtype=np.float64)
        return certificate


def _interval_box_is_inside(domain, bounds, region):

    from mpmath.ctx_iv import MPIntervalContext

    iv = MPIntervalContext()
    iv.dps = 40
    zero = iv.mpf(0)
    vec = lambda x: [iv.mpf(float(v)) for v in x]
    add = lambda x, y: [a + b for a, b in zip(x, y)]
    sub = lambda x, y: [a - b for a, b in zip(x, y)]
    scale = lambda a, x: [a * v for v in x]
    dot = lambda x, y: sum((a*b for a, b in zip(x, y)), zero)
    cross = lambda x, y: [x[1]*y[2]-x[2]*y[1], x[2]*y[0]-x[0]*y[2], x[0]*y[1]-x[1]*y[0]]

    def length(v):
        return iv.sqrt(sum((a**2 for a in v), zero))

    def unit(v):
        norm = length(v)
        if not norm.a > 0:
            raise ArithmeticError("区间包含坐标奇点")
        return [x / norm for x in v]

    def strictly_between(value, lower, upper):
        return bool(value.a > iv.mpf(float(lower)).b and value.b < iv.mpf(float(upper)).a)

    if np.asarray(bounds).shape != (domain.dimension, 2) or not np.all(bounds[:, 0] < bounds[:, 1]):
        return False
    if not (np.all(bounds[:, 0] > domain.lower) and np.all(bounds[:, 1] < domain.upper)):
        return False
    y = [iv.mpf([float(a), float(b)]) for a, b in bounds]
    xyz = [None] * domain.n_atoms
    i, j, k = domain.bases
    xyz[i], xyz[j] = vec([0, 0, 0]), [y[0], zero, zero]
    xyz[k] = [y[1]*iv.cos(y[2]), y[1]*iv.sin(y[2]), zero]
    remaining = list(enumerate(domain.z_matrix))
    try:
        while remaining:
            pending = []
            for offset, (atom, (a, b, c)) in remaining:
                if any(xyz[v] is None for v in (a, b, c)):
                    pending.append((offset, (atom, (a, b, c))))
                    continue
                r, theta, phi = y[3+3*offset:6+3*offset]
                v1, v2 = sub(xyz[a], xyz[b]), sub(xyz[a], xyz[c])
                normal = unit(cross(v1, v2))
                second = unit(cross(v1, normal))
                direction = unit(add(scale(iv.sin(phi), normal), scale(iv.cos(phi), second)))
                xyz[atom] = sub(add(xyz[a], scale(r*iv.sin(theta), direction)), scale(r*iv.cos(theta), unit(v1)))
            if len(pending) == len(remaining):
                return False
            remaining = pending
        for (a, b), lower, upper in zip(domain.bond_pairs, domain.bond_lower, domain.bond_upper):
            if not strictly_between(length(sub(xyz[a], xyz[b])), lower, upper):
                return False
        for (a, b, c), lower, upper in zip(domain.angle_triples, domain.angle_lower, domain.angle_upper):
            cosine = dot(unit(sub(xyz[a], xyz[b])), unit(sub(xyz[c], xyz[b])))
            if not (cosine.a > iv.cos(iv.mpf(float(upper))).b and cosine.b < iv.cos(iv.mpf(float(lower))).a):
                return False
        for (a, b), connected, threshold in zip(domain.all_pairs, domain.expected_bonds, domain.connectivity_thresholds):
            distance = length(sub(xyz[a], xyz[b]))
            if not distance.a > iv.mpf(.65).b:
                return False
            if connected and not distance.b < iv.mpf(float(threshold)).a:
                return False
            if not connected and not distance.a > iv.mpf(float(threshold)).b:
                return False
        for item in domain.stereo:
            a, b, c, d = item["neighbors"]
            volume = dot(sub(xyz[a], xyz[d]), cross(sub(xyz[b], xyz[d]), sub(xyz[c], xyz[d])))
            if not (item["sign"] * volume).a > 0:
                return False
        a, b, c, d = domain.torsion
        axis = unit(sub(xyz[c], xyz[b]))
        first, last = sub(xyz[a], xyz[b]), sub(xyz[d], xyz[c])
        v = sub(first, scale(dot(first, axis), axis))
        w = sub(last, scale(dot(last, axis), axis))
        cosine_numerator = dot(v, w)
        return bool(cosine_numerator.a > 0 if region == 0 else cosine_numerator.b < 0)
    except (ArithmeticError, ValueError, ZeroDivisionError):
        return False


def certify_interior_boxes(domain, seeds=None, max_bisections=52):

    if max_bisections < 0 or max_bisections > 52:
        raise ValueError("内盒最多 52 次预定二分")
    if seeds is None:
        seeds = domain.reference_y[None]
    seeds = np.asarray(seeds, dtype=np.float64).reshape(-1, domain.dimension)
    seeds = seeds[domain.valid(seeds)]
    regions = domain.region(seeds) if len(seeds) else np.empty(0, dtype=int)
    boxes, looks = [], []
    for region in (0, 1):
        candidates = seeds[regions == region]
        if not len(candidates):
            return {"status": "unresolved", "reason": f"缺少区域 {region} 的合法种子", "bounds": None}
        center = candidates[0]

        radius = np.minimum(center - domain.lower, domain.upper - center) / 4
        for step in range(max_bisections + 1):
            bounds = np.column_stack([center - radius, center + radius])
            if _interval_box_is_inside(domain, bounds, region):
                boxes.append(bounds)
                looks.append(step)
                break
            radius *= .5
        else:
            return {"status": "unresolved", "reason": f"区域 {region} 在固定二分上限内未证成", "bounds": None}
    bounds = np.stack(boxes)
    exact_volumes = [_rational_volume(box) for box in bounds]
    volume = np.array([np.nextafter(float(v), 0.) for v in exact_volumes])
    if not np.all(volume > 0):
        return {"status": "unresolved", "reason": "内盒体积不可用", "bounds": None}
    domain.interior_boxes = bounds
    return {"status": "certified", "bounds": bounds.tolist(), "volumes": volume.tolist(),
            "volume_upper": [float(np.nextafter(float(v), np.inf)) for v in exact_volumes],
            "exact_volumes": [str(v) for v in exact_volumes],
            "global_box_volume_bounds": list(domain.box_volume_bounds),
            "bisections": looks, "arithmetic": "mpmath interval, 40 decimal digits",
            "constraints": "所有 Z 坐标范围、化学键、成键角、碰撞、连接图、声明碳手性和区域二面角"}


def points_in_box(y, bounds):
    y, bounds = np.asarray(y), np.asarray(bounds)
    return ((y >= bounds[:, 0]) & (y <= bounds[:, 1])).all(axis=1)


def _rational_volume(bounds):
    volume = Fraction(1)
    for lower, upper in bounds:
        volume *= Fraction.from_float(float(upper)) - Fraction.from_float(float(lower))
    return volume
