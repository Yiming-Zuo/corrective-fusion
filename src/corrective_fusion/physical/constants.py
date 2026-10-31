from dataclasses import dataclass
from fractions import Fraction
import numpy as np

from .statistics import Interval, constant_interval


@dataclass
class PositiveControls:
    coefficients: np.ndarray
    shrinkage: np.ndarray
    exact_floor: np.ndarray
    lower_density: float
    r: float
    uniform_dimension: int
    floor_error: np.ndarray
    exact_volumes: tuple | None = None

    def to_dict(self):
        return {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in vars(self).items()}


def _positive_residual(pair_phi, pair_region, pair_log_pre, pair_u, inside_boxes, box_volumes, domain_box_volume, alpha):
    phi = np.asarray(pair_phi, dtype=float)
    region, log_pre, u = np.asarray(pair_region), np.asarray(pair_log_pre), np.asarray(pair_u)
    inside = np.asarray(inside_boxes, dtype=bool)
    volumes, alpha = np.asarray(box_volumes, dtype=float), np.asarray(alpha, dtype=float)
    if phi.ndim != 3 or phi.shape[1] != 2 or phi.shape[2] != len(alpha) or region.shape != phi.shape[:2] or log_pre.shape != region.shape:
        raise ValueError("常数 bank 必须保留完整 antithetic pairs")
    if inside.shape != (*region.shape, 2) or u.shape[0] != len(phi) or u.ndim != 2:
        raise ValueError("内盒指示或原 uniform 输入维度不匹配")
    if not np.isfinite(phi).all() or not np.isfinite(log_pre).all() or np.any((u <= 0) | (u >= 1)):
        raise ValueError("非有限提议或 uniform 端点不能进入正值 bank")
    if volumes.shape != (2,) or np.any(volumes <= 0) or domain_box_volume <= 0:
        raise ValueError("须有两个经几何认证的正体积内盒")
    r = float(np.sum(np.abs(alpha)))
    if r > 2+1e-12 or np.max(np.abs(phi), initial=0) > 1+1e-12:
        raise ValueError("正值常数需要全部系数 L1≤2 和特征界")
    ell = float(np.nextafter(np.exp(-r)*0.02/domain_box_volume, 0.0))
    a = ell*volumes
    exponential = np.exp(-np.einsum("pad,d->pa", phi, alpha))
    residual = np.empty((len(phi), 2))
    for R in (0, 1):
        if np.any(inside[:, :, R] & (region != R)):
            raise ValueError("内盒证书与实际域/区域判定矛盾")
        g = (region == R)*exponential
        g0 = ell*inside[:, :, R]*np.exp(-log_pre)
        if np.any(g0 > g+64*np.finfo(float).eps*np.exp(r)):
            raise ValueError("内盒控制不满足 0≤g0≤g；检查 q_pre/box 约定")
        residual[:, R] = np.mean(g-g0, axis=1)
    quadratic = (u-0.5)**2-1/12
    return residual, quadratic, a, ell, r


def fit_positive_controls(pair_phi, pair_region, pair_log_pre, pair_u, inside_boxes, box_volumes, domain_box_volume, alpha, *, exact_volumes=None):

    Y, Q, a, ell, r = _positive_residual(pair_phi, pair_region, pair_log_pre, pair_u, inside_boxes, box_volumes, domain_box_volume, alpha)
    if exact_volumes is not None:
        exact = [Fraction.from_float(ell)*Fraction(v) for v in exact_volumes]
        a = np.asarray([float(v) for v in exact])
        floor_error = np.asarray([float(np.nextafter(float(abs(Fraction.from_float(estimate)-real)), np.inf)) for estimate, real in zip(a, exact)])
    else:

        exact = [Fraction.from_float(ell)*Fraction.from_float(float(v)) for v in box_volumes]
        floor_error = np.asarray([float(np.nextafter(float(abs(Fraction.from_float(estimate)-real)), np.inf)) for estimate, real in zip(a, exact)])
    b = 180*(Q.T @ Y)/len(Y)
    maximum = np.maximum(-b/12, b/6).sum(axis=0)
    shrinkage = np.ones(2)
    np.divide(a-floor_error, 2*maximum, out=shrinkage, where=maximum > 0)
    shrinkage = np.minimum(1, shrinkage)
    return PositiveControls(b, shrinkage, a, ell, r, Q.shape[1], floor_error,
                            tuple(exact_volumes) if exact_volumes is not None else None)


def positive_constant_samples(pair_phi, pair_region, pair_log_pre, pair_u, inside_boxes, box_volumes, domain_box_volume, alpha, controls):
    Y, Q, a, ell, r = _positive_residual(pair_phi, pair_region, pair_log_pre, pair_u, inside_boxes, box_volumes, domain_box_volume, alpha)
    if Q.shape[1] != controls.uniform_dimension or ell != controls.lower_density or r != controls.r:
        raise ValueError("常数证书使用了与优化半 bank 不同的候选或内盒")
    if controls.exact_volumes is None and not np.array_equal(a, controls.exact_floor):
        raise ValueError("内盒体积变化")
    if controls.exact_volumes is not None and any(Fraction(v) < Fraction.from_float(float(low)) for v, low in zip(controls.exact_volumes, box_volumes)):
        raise ValueError("声明的精确体积小于内盒体积下界")
    a = controls.exact_floor
    T = a+Y-(Q @ controls.coefficients)*controls.shrinkage
    lower, upper = a/2, np.exp(r)+2*a
    tolerance = 64*np.finfo(float).eps*np.maximum(1, upper)
    if np.any(T <= 0) or np.any(T < lower-tolerance) or np.any(T > upper+tolerance):
        raise ValueError("正值构造数值失败；不截断修补")
    return T, lower, upper


@dataclass
class ConstantCertificate:
    estimates: np.ndarray
    intervals: tuple
    covariance: np.ndarray
    log_ratio: float
    log_ratio_interval: Interval
    point_error: float
    point_gate: bool
    status: str
    pair_count: int
    controls: dict | None = None
    structural_support: tuple | None = None

    def to_dict(self):
        return {"estimates": self.estimates.tolist(), "intervals": [x.to_dict() for x in self.intervals],
                "covariance": self.covariance.tolist(), "log_ratio": self.log_ratio,
                "log_ratio_interval": self.log_ratio_interval.to_dict(), "point_error": self.point_error,
                "point_gate": self.point_gate, "status": self.status, "pair_count": self.pair_count,
                "controls": self.controls, "structural_support": self.structural_support}


def certify_positive_constants(T, lower, upper, *, delta, controls=None, point_tolerance=0.002):
    T, lower, upper = np.asarray(T), np.asarray(lower), np.asarray(upper)
    if T.ndim != 2 or T.shape[1] != 2 or len(T) < 2:
        raise ValueError("常数证书至少需要两个独立 pairs")
    raw_intervals = tuple(constant_interval(T[:, R], float(np.nextafter(lower[R], 0.0)), float(np.nextafter(upper[R], np.inf)), delta/2) for R in (0, 1))
    numerical = np.zeros(2) if controls is None else controls.floor_error
    intervals = tuple(Interval(float(np.nextafter(i.low-numerical[R], 0.0)), float(np.nextafter(i.high+numerical[R], np.inf)), i.status) for R, i in enumerate(raw_intervals))
    estimates = T.mean(axis=0)
    log_point = float(np.log(estimates[0]/estimates[1]))
    log_ci = Interval(float(np.nextafter(np.log(intervals[0].low/intervals[1].high), -np.inf)),
                      float(np.nextafter(np.log(intervals[0].high/intervals[1].low), np.inf)))
    error = max(log_point-log_ci.low, log_ci.high-log_point)
    incompatible = any(i.status != "ok" for i in intervals)
    return ConstantCertificate(estimates, intervals, np.cov(T, rowvar=False, ddof=1)/len(T), log_point,
                               log_ci, error, bool(error <= point_tolerance and not incompatible),
                               "incompatible_certificate" if incompatible else "ok", len(T),
                               controls.to_dict() if controls else None,
                               (lower.tolist(), upper.tolist()))


def plain_constant_estimates(pair_phi, pair_region, alpha):

    r = np.asarray(pair_region)
    ex = np.exp(-np.einsum("pad,d->pa", np.asarray(pair_phi), np.asarray(alpha)))
    values = np.column_stack([np.mean((r == R)*ex, axis=1) for R in (0, 1)])
    return {"estimates": values.mean(axis=0), "covariance": np.cov(values, rowvar=False)/len(values),
            "status": "uncertified_missing_interior_boxes", "point_gate": False}


def expected_squared_log_error_bound(variance_upper, mean_lower, sample_lower, sample_upper, n):

    if min(mean_lower, sample_lower) <= 0 or n < 1 or variance_upper < 0 or sample_upper < sample_lower:
        raise ValueError("log 均方误差界需要严格正结构范围")
    derivative = 1/min(mean_lower, sample_lower)
    lipschitz = derivative**2*variance_upper/n
    support = np.log(sample_upper/sample_lower)**2
    return float(min(lipschitz, support))


def partition_calibration_pairs(pair_region, *, dictionary_size=4096, first_proposals=2**18):

    region = np.asarray(pair_region)
    if region.ndim != 2 or region.shape[1] != 2 or first_proposals % 2:
        raise ValueError("初始 bank 必须由完整 antithetic pairs 组成")
    total_pairs = first_proposals//2
    if len(region) < total_pairs:
        raise ValueError("未达到配置的第一 bank 前缀")
    hits = np.cumsum(np.isin(region[:total_pairs], (0, 1)).sum(axis=1))
    matches = np.flatnonzero(hits >= dictionary_size)
    if not len(matches):
        raise ValueError("第一前缀合法点不足，字典 unresolved；禁止借后续角色补齐")
    end = int(matches[0])+1
    optimization = (total_pairs-end)//2
    if total_pairs-end-optimization < 2:
        raise ValueError("独立证书 half-bank 不足两个 pairs")
    legal = np.argwhere(np.isin(region[:end], (0, 1)))[:dictionary_size]
    return {"dictionary_pair_stop": end, "dictionary_rows": legal,
            "optimization_pair_slice": (end, end+optimization),
            "certificate_pair_slice": (end+optimization, total_pairs)}
