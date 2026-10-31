from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from scipy.integrate import quad

R_KCAL = 0.00198720425864083
SOURCE_ORDER = ("mace_off23_l", "mace_off23_m", "aimnet2_mean", "mace_off24_m")


def _module(values):
    return torch if isinstance(values, torch.Tensor) else np


def _array(values, like):
    if isinstance(like, torch.Tensor):
        return torch.as_tensor(values, dtype=like.dtype, device=like.device)
    return np.asarray(values, dtype=np.float64)


def _batch(y, shape):
    if not isinstance(y, torch.Tensor):
        y = np.asarray(y, dtype=np.float64)
    if y.ndim != len(shape) + 1 or tuple(y.shape[1:]) != tuple(shape):
        raise ValueError(f"输入必须为 [batch,{','.join(map(str, shape))}]")
    return y


class AnalyticDomain:


    dimension = 6
    n_atoms = 4
    atomic_numbers = np.array([8, 6, 6, 7])
    symbols = ["O", "C", "C", "N"]
    reference_lengths = np.array([1.4, 1.5, 1.3])
    reference_angles = np.deg2rad([110.0, 108.0])
    periodic = np.array([False, False, False, False, False, True])

    def __init__(self):
        self.lower = np.r_[0.8 * self.reference_lengths, self.reference_angles - np.pi / 6, -np.pi]
        self.upper = np.r_[1.2 * self.reference_lengths, self.reference_angles + np.pi / 6, np.pi]
        self.volume = float(np.prod(self.upper - self.lower))
        self.reference_y = np.r_[self.reference_lengths, self.reference_angles, 0.0]
        self.reference = self.to_cartesian(self.reference_y[None])[0]
        self.record = dict(kind="controlled_engineering_fixture", dimension=6,
                           chemical_benchmark=False, lower=self.lower.tolist(), upper=self.upper.tolist(),
                           coordinate_order=["r01", "r12", "r23", "theta012", "theta123", "phi0123"],
                           physical_measure="r01^2 r12^2 r23^2 sin(theta012) sin(theta123) dy")

    def valid(self, y):
        y = _batch(y, (6,))
        xp = _module(y)
        lower, upper = _array(self.lower, y), _array(self.upper, y)
        return xp.isfinite(y).all(axis=-1) & (y >= lower).all(axis=-1) & (y <= upper).all(axis=-1)

    def region(self, y):
        y = _batch(y, (6,))
        xp = _module(y)
        wrapped = (y[:, 5] + np.pi) % (2 * np.pi) - np.pi
        result = (xp.abs(wrapped) >= np.pi / 2)
        return result.to(torch.int64) if isinstance(y, torch.Tensor) else result.astype(np.int64)

    def log_jacobian(self, y):
        y = _batch(y, (6,))
        xp = _module(y)
        return 2 * xp.log(y[:, :3]).sum(axis=-1) + xp.log(xp.sin(y[:, 3:5])).sum(axis=-1)

    def to_cartesian(self, y):
        y = _batch(y, (6,))
        xp = _module(y)
        r1, r2, r3, theta1, theta2, phi = [y[:, j] for j in range(6)]
        zero = r1 * 0
        atom0 = xp.stack((zero, zero, zero), axis=-1)
        atom1 = xp.stack((r1, zero, zero), axis=-1)
        axis = xp.stack((-xp.cos(theta1), xp.sin(theta1), zero), axis=-1)
        normal = xp.stack((-xp.sin(theta1), -xp.cos(theta1), zero), axis=-1)
        binormal = xp.stack((zero, zero, zero + 1), axis=-1)
        atom2 = atom1 + r2[:, None] * axis
        transverse = xp.cos(phi)[:, None] * normal + xp.sin(phi)[:, None] * binormal
        atom3 = atom2 + r3[:, None] * (-xp.cos(theta2)[:, None] * axis + xp.sin(theta2)[:, None] * transverse)
        return xp.stack((atom0, atom1, atom2, atom3), axis=1)

    def from_cartesian(self, xyz):
        xyz = _batch(xyz, (4, 3))
        xp = _module(xyz)
        bonds = [xyz[:, j + 1] - xyz[:, j] for j in range(3)]
        norm = lambda a: xp.sqrt((a * a).sum(axis=-1))
        lengths = [norm(b) for b in bonds]
        units = [b / r[:, None] for b, r in zip(bonds, lengths)]
        clip = torch.clamp if isinstance(xyz, torch.Tensor) else np.clip
        theta1 = xp.arccos(clip(-(units[0] * units[1]).sum(axis=-1), -1.0, 1.0))
        theta2 = xp.arccos(clip(-(units[1] * units[2]).sum(axis=-1), -1.0, 1.0))
        axis = units[1]
        v = -units[0] + (units[0] * axis).sum(axis=-1)[:, None] * axis
        w = units[2] - (units[2] * axis).sum(axis=-1)[:, None] * axis
        cross = torch.linalg.cross(axis, v) if isinstance(xyz, torch.Tensor) else np.cross(axis, v)
        phi = xp.arctan2((cross * w).sum(axis=-1), (v * w).sum(axis=-1))
        return xp.stack((*lengths, theta1, theta2, phi), axis=-1)

    def interior_boxes(self):
        boxes = []
        for region, interval in ((0, (-np.pi / 4, np.pi / 4)), (1, (3 * np.pi / 4, 7 * np.pi / 8))):
            lower = self.lower + 0.1 * (self.upper - self.lower)
            upper = self.upper - 0.1 * (self.upper - self.lower)
            lower[5], upper[5] = interval
            boxes.append(dict(lower=lower.tolist(), upper=upper.tolist(), volume=float(np.prod(upper - lower)),
                              region=region, proof="其余五维严格包含于冻结合法盒，扭转区间严格包含于对应区域"))
        return boxes


@dataclass
class AnalyticEnergy:
    system: "AnalyticSystem"
    source: str | int | None = None

    def evaluate(self, xyz):
        return np.asarray(self.system.energy(self.system.domain.from_cartesian(xyz), self.source), dtype=np.float64)

    def energy_tensor(self, xyz):
        return self.system.energy(self.system.domain.from_cartesian(xyz), self.source)


class AnalyticSystem:


    source_order = SOURCE_ORDER
    purpose = "controlled_engineering_fixture"

    source_coefficients = np.array([[-0.50, 0.15, 0.35], [-0.65, -0.10, 0.70],
                                    [-0.20, 0.45, -0.05], [-0.35, 0.10, 0.25]])
    target_coefficients = np.array([-0.45, 0.25, 0.12])
    radial_strength = 0.35
    angular_strength = 0.20

    def __init__(self, temperature=300.0):
        if temperature <= 0 or not np.isfinite(temperature):
            raise ValueError("温度须为有限正数")
        self.temperature = float(temperature)
        self.rt = R_KCAL * self.temperature
        self.domain = AnalyticDomain()
        self.hf = AnalyticEnergy(self)
        self.source_adapters = [AnalyticEnergy(self, index) for index in range(4)]

    def _base(self, y):
        lengths = _array(self.domain.reference_lengths, y)
        angles = _array(self.domain.reference_angles, y)
        radial = ((y[:, :3] - lengths) / (0.2 * lengths)) ** 2
        angular = ((y[:, 3:5] - angles) / (np.pi / 6)) ** 2
        return self.radial_strength * radial.sum(axis=-1) + self.angular_strength * angular.sum(axis=-1)

    def _torsion(self, y):
        xp = _module(y)
        phi = y[:, 5]
        return xp.stack((xp.cos(phi), xp.cos(2 * phi), xp.sin(3 * phi)), axis=-1)

    def energy(self, y, source=None):
        y = _batch(y, (6,))
        if isinstance(source, str):
            source = self.source_order.index(source)
        coefficients = self.target_coefficients if source is None else self.source_coefficients[int(source)]
        return self.rt * (self._base(y) + (self._torsion(y) * _array(coefficients, y)).sum(axis=-1))

    def sources(self, y):
        y = _batch(y, (6,))
        coefficients = _array(self.source_coefficients, y)
        return self.rt * (self._base(y)[:, None] + self._torsion(y) @ coefficients.T)

    def torch_log_target(self, y, source=None):
        if not isinstance(y, torch.Tensor):
            raise TypeError("FAB 目标要求 torch Tensor")
        values = -self.energy(y, source) / self.rt + self.domain.log_jacobian(y)
        return torch.where(self.domain.valid(y), values, torch.full_like(values, -torch.inf))

    def log_target(self, y, source=None):
        if isinstance(y, torch.Tensor):
            return self.torch_log_target(y, source)
        y = _batch(y, (6,))
        return np.where(self.domain.valid(y), -self.energy(y, source) / self.rt + self.domain.log_jacobian(y), -np.inf)

    def certificates(self):
        domain = self.domain
        sin_min = np.minimum(np.sin(domain.lower[3:5]), np.sin(domain.upper[3:5]))
        sin_max = np.where((domain.lower[3:5] <= np.pi / 2) & (domain.upper[3:5] >= np.pi / 2),
                           1.0, np.maximum(np.sin(domain.lower[3:5]), np.sin(domain.upper[3:5])))
        log_j_min = 2 * np.log(domain.lower[:3]).sum() + np.log(sin_min).sum()
        log_j_max = 2 * np.log(domain.upper[:3]).sum() + np.log(sin_max).sum()
        a, b, c = self.target_coefficients
        base_max = 3 * self.radial_strength + 2 * self.angular_strength
        energies = {"global": (-np.abs(self.target_coefficients).sum(), base_max + np.abs(self.target_coefficients).sum()),
                    "C": (min(0, a) - abs(b) - abs(c), base_max + max(0, a) + abs(b) + abs(c)),
                    "O": (min(0, -a) - abs(b) - abs(c), base_max + max(0, -a) + abs(b) + abs(c))}

        def outward(pair):
            margin = 128 * np.finfo(float).eps * max(1.0, *(abs(x) for x in pair))
            return [float(np.nextafter(pair[0] - margin, -np.inf)), float(np.nextafter(pair[1] + margin, np.inf))]

        return dict(purpose=self.purpose, domain="analytic frozen six-dimensional box",
                    energy_bounds={name: outward((low * self.rt, high * self.rt)) for name, (low, high) in energies.items()},
                    log_f_bounds={name: outward((log_j_min - high, log_j_max - low)) for name, (low, high) in energies.items()},
                    log_jacobian_bounds=outward((log_j_min, log_j_max)), boxes=domain.interior_boxes(),
                    proof="三角函数值域和非负平方项给势能界；正长度与有界角的单调界给 J；逐项外扩浮点包络",
                    proposal_density_bound=False)

    def reference(self, midpoint_cells=4096):

        if midpoint_cells < 32:
            raise ValueError("独立参考每区间至少用32个中点")
        factors = []

        def integrate(function, low, high, second_bound):
            step = (high - low) / midpoint_cells
            nodes = low + (np.arange(midpoint_cells) + 0.5) * step
            values = function(nodes)
            center = float(step * np.sum(values))
            remainder = (high - low) ** 3 * second_bound / (24 * midpoint_cells ** 2)
            roundoff = 16 * midpoint_cells * np.finfo(float).eps * (high - low) * np.max(np.abs(values))
            error = float(np.nextafter(remainder + roundoff, np.inf))
            value, estimated_error = quad(function, low, high, epsabs=1e-12, epsrel=1e-12)
            if not center - error <= value <= center + error:
                raise ArithmeticError("独立求积点值落在解析中点包络外")
            return float(value), (float(np.nextafter(center - error, -np.inf)),
                                  float(np.nextafter(center + error, np.inf))), float(estimated_error)

        for j, r0 in enumerate(self.domain.reference_lengths):
            low, high, delta = self.domain.lower[j], self.domain.upper[j], 0.2 * r0
            k = self.radial_strength
            derivative = 2 / low + 2 * k / delta
            second_log = 2 / low ** 2 + 2 * k / delta ** 2
            result = integrate(lambda r: r ** 2 * np.exp(-k * ((r - r0) / delta) ** 2),
                               low, high, high ** 2 * (derivative ** 2 + second_log))
            factors.append(result)
        for j, theta0 in enumerate(self.domain.reference_angles):
            low, high, delta = self.domain.lower[3 + j], self.domain.upper[3 + j], np.pi / 6
            k = self.angular_strength
            sin_min = min(np.sin(low), np.sin(high))
            derivative = max(abs(1 / np.tan(low)), abs(1 / np.tan(high))) + 2 * k / delta
            second_log = 1 / sin_min ** 2 + 2 * k / delta ** 2
            result = integrate(lambda theta: np.sin(theta) * np.exp(-k * ((theta - theta0) / delta) ** 2),
                               low, high, derivative ** 2 + second_log)
            factors.append(result)
        a, b, c = self.target_coefficients
        phi_fn = lambda phi: np.exp(-(a * np.cos(phi) + b * np.cos(2 * phi) + c * np.sin(3 * phi)))
        derivative = abs(a) + 2 * abs(b) + 3 * abs(c)
        second_log = abs(a) + 4 * abs(b) + 9 * abs(c)
        second_bound = np.exp(abs(a) + abs(b) + abs(c)) * (derivative ** 2 + second_log)
        phi_c = integrate(phi_fn, -np.pi / 2, np.pi / 2, second_bound)
        halves_o = [integrate(phi_fn, low, high, second_bound)
                    for low, high in ((-np.pi, -np.pi / 2), (np.pi / 2, np.pi))]
        phi_o = (sum(x[0] for x in halves_o), tuple(sum(x[1][j] for x in halves_o) for j in (0, 1)), sum(x[2] for x in halves_o))
        common = np.prod([x[0] for x in factors])
        common_bounds = np.prod([x[1] for x in factors], axis=0)
        integrals, bounds = {}, {}
        for name, phi in (("C", phi_c), ("O", phi_o)):
            integrals[name] = float(common * phi[0])
            value = common_bounds * np.asarray(phi[1])
            bounds[name] = [float(np.nextafter(value[0], -np.inf)), float(np.nextafter(value[1], np.inf))]
        c_low, c_high = bounds["C"]
        o_low, o_high = bounds["O"]
        if min(c_low, o_low) <= 0:
            raise ArithmeticError("参考区域积分包络非正")
        p = integrals["C"] / (integrals["C"] + integrals["O"])
        free_energy = -self.rt * np.log(integrals["C"] / integrals["O"])
        p_bounds = [float(np.nextafter(c_low / (c_low + o_high), -np.inf)),
                    float(np.nextafter(c_high / (c_high + o_low), np.inf))]
        free_bounds = [float(np.nextafter(-self.rt * np.log(c_high / o_low), -np.inf)),
                       float(np.nextafter(-self.rt * np.log(c_low / o_high), np.inf))]
        return dict(p=float(p), free_energy=float(free_energy), I_C=integrals["C"], I_O=integrals["O"],
                    error_bounds=dict(I_C=bounds["C"], I_O=bounds["O"], p=p_bounds, free_energy=free_bounds),
                    method="independent separable 1D quadrature; analytic composite-midpoint remainder enclosure",
                    midpoint_cells=int(midpoint_cells), production_samples_used=0,
                    purpose=self.purpose, physical_jacobian_included=True)
