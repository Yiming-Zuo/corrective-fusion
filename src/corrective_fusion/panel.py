from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from typing import Iterable

import mpmath as mp
from mpmath.ctx_iv import MPIntervalContext
import numpy as np
from .molecules import molecule_label


def _interval_context():
    context = MPIntervalContext()
    context.prec = 180
    return context


def _iv_exact(context, value):
    if isinstance(value, Fraction):
        return context.mpf(value.numerator) / context.mpf(value.denominator)
    return context.mpf(float(value))


def _iv_lower(value):
    return float(np.nextafter(float(value.a), -math.inf))


def _iv_upper(value):
    return float(np.nextafter(float(value.b), math.inf))


def _validate_delta(delta):
    if not math.isfinite(float(delta)) or not 0 < delta < 1:
        raise ValueError("错误概率必须严格介于 0 和 1")


def outward(value: mp.mpf | float, direction: float) -> float:
    return float(np.nextafter(float(value), direction))


def betting_upper(values: Iterable[float], bounds: Iterable[float], delta: float = Fraction(1, 360)) -> float:

    x, b = np.asarray(values, dtype=float), np.asarray(bounds, dtype=float)
    if x.shape != b.shape or x.ndim != 1 or not len(x) or not 0 < delta < 1:
        raise ValueError("需要同长度的一维独立块与预先有效上界")
    if not np.isfinite(x).all() or not np.isfinite(b).all() or np.any(x > b):
        raise ValueError("上界必须覆盖全部可达状态；非有限或超界数据不能通过")
    iv = _interval_context()
    product = _iv_exact(iv, delta)
    for bi, xi in zip(b, x):
        product *= _iv_exact(iv, bi) - _iv_exact(iv, xi)
    result = sum((_iv_exact(iv, bi) for bi in b), iv.mpf(0)) / len(x) - iv.power(product, iv.mpf(1) / len(x))
    return _iv_upper(result)


def halfwidth_gate(group_means, structural_maximum: float, delta: float = Fraction(1, 360)) -> dict:
    _validate_delta(delta)
    x = np.asarray(group_means, dtype=float)
    if x.shape != (5,):
        return {"status": "undecided", "reason": "半宽门需要完整五个独立组，每组先平均四批，不能把批次当组"}
    if not np.isfinite(x).all() or not math.isfinite(structural_maximum):
        return {"status": "undecided", "reason": "无有限的全路径区间半宽上界"}
    if structural_maximum < 0 or np.any(x < 0) or np.any(x > structural_maximum):
        return {"status": "incompatible", "reason": "半宽必须非负，且全路径范围必须覆盖全部组"}
    upper = betting_upper(x, np.full(len(x), structural_maximum), delta)
    return {"status": "pass" if Fraction.from_float(upper) <= Fraction(3, 20) else "undecided", "upper_kcal_mol": upper}


def constant_variance_gate(distances_upper, variances_lower, distance_bound: float,
                           delta: float = Fraction(1, 360)) -> dict:
    _validate_delta(delta)
    d, v = np.asarray(distances_upper, float), np.asarray(variances_lower, float)
    if d.shape != (5,) or v.shape != (5,):
        return {"status": "undecided", "reason": "常数方差门需要同一分子的完整五个独立组"}
    if not np.isfinite(d).all() or not np.isfinite(v).all():
        return {"status": "undecided", "reason": "完整算法距离或方差界非有限"}
    if np.any(d < 0) or np.any(v < 0):
        raise ValueError("完整算法距离与方差必须非负且逐组配对")
    if not math.isfinite(distance_bound) or distance_bound <= 0:
        return {"status": "undecided", "reason": "缺少所有可达状态的 B_D 证书"}
    if np.any(d > distance_bound):
        return {"status": "incompatible", "reason": "算法距离超出 B_D"}
    iv = _interval_context()
    product = iv.mpf(1)
    bd = _iv_exact(iv, distance_bound)
    for di, vi in zip(d, v):
        product *= (bd - _iv_exact(iv, di) + iv.mpf(1) / 20 * _iv_exact(iv, vi)) / bd
    lower = _iv_lower(product)
    passed = product.a >= (1 / _iv_exact(iv, delta)).b
    return {"status": "pass" if passed else "undecided", "bet_lower": lower}


@lru_cache(maxsize=1)
def _sign_vertex_inverses():

    signs = tuple(itertools.product((-1, 1), repeat=4))
    combinations = []
    for selected in itertools.combinations(range(16), 4):
        matrix = [[Fraction(signs[row][col], 4) for col in range(4)] +
                  [Fraction(int(i == col)) for col in range(4)] for i, row in enumerate(selected)]
        for col in range(4):
            pivot = next((i for i in range(col, 4) if matrix[i][col]), None)
            if pivot is None:
                break
            matrix[col], matrix[pivot] = matrix[pivot], matrix[col]
            divisor = matrix[col][col]
            matrix[col] = [v / divisor for v in matrix[col]]
            for row in range(4):
                if row != col:
                    multiplier = matrix[row][col]
                    matrix[row] = [x - multiplier*y for x, y in zip(matrix[row], matrix[col])]
        else:
            combinations.append((selected, tuple(tuple(row[4:]) for row in matrix)))
    return signs, combinations


def bias_gate(bias_intervals: np.ndarray, signed_bounds: np.ndarray,
              delta: float = Fraction(1, 360)) -> dict:

    _validate_delta(delta)
    intervals = np.asarray(bias_intervals, dtype=float)
    signs, combinations = _sign_vertex_inverses()
    bounds = np.asarray(signed_bounds, dtype=float)
    if intervals.shape != (4, 5, 2):
        return {"status": "undecided", "reason": "偏差门需要完整4分子×5独立组的条件偏差区间"}
    if bounds.shape != (16, 4) or not np.isfinite(intervals).all() or not np.isfinite(bounds).all():
        return {"status": "undecided", "reason": "缺少逐符号、逐分子的全状态偏差上界"}
    if np.any(intervals[:, :, 0] > intervals[:, :, 1]):
        raise ValueError("条件偏差区间上下界颠倒")
    n_groups, n = 5, 20
    rhs = []
    iv = _interval_context()
    for sign, bound in zip(signs, bounds):
        x = np.where(np.asarray(sign)[:, None] > 0, intervals[:, :, 1], -intervals[:, :, 0])
        if np.any(x > bound[:, None]):
            return {"status": "incompatible", "reason": "偏差范围证书未覆盖观测集合"}
        product = _iv_exact(iv, delta) / 16
        for bi, xi in zip(np.repeat(bound, n_groups), x.ravel()):
            product *= _iv_exact(iv, bi) - _iv_exact(iv, xi)
        value = sum((_iv_exact(iv, bi) for bi in bound), iv.mpf(0)) / 4 - iv.power(product, iv.mpf(1) / n)
        rounded = _iv_upper(value)
        if not math.isfinite(rounded):
            return {"status": "undecided", "reason": "偏差外集合范围不可表示"}
        rhs.append(Fraction.from_float(rounded))

    vertices = set()
    for selected, inverse in combinations:
        vertex = tuple(sum((coefficient*rhs[i] for coefficient, i in zip(row, selected)), Fraction(0)) for row in inverse)
        if all(sum((s*v for s, v in zip(sign, vertex)), Fraction(0)) <= 4*b for sign, b in zip(signs, rhs)):
            vertices.add(vertex)
    if not vertices:
        return {"status": "incompatible", "reason": "16个必要条件的交集为空"}
    lower = [min(v[j] for v in vertices) for j in range(4)]
    upper = [max(v[j] for v in vertices) for j in range(4)]
    center = [Fraction.from_float(float((lo + hi) / 2)) for lo, hi in zip(lower, upper)]
    radius = [max(abs(lo-c), abs(hi-c), Fraction(1, 2**100)) for lo, hi, c in zip(lower, upper, center)]
    qdiag = [float(np.nextafter(float(4*r*r), math.inf)) for r in radius]
    if not all(math.isfinite(q) and q > 0 for q in qdiag):
        return {"status": "undecided", "reason": "偏差外椭球数值范围不可表示"}
    exact_q = list(map(Fraction.from_float, qdiag))
    verified = all(sum(((v[j]-center[j])**2/exact_q[j] for j in range(4)), Fraction(0)) <= 1 for v in vertices)
    value = (sum((_iv_exact(iv, abs(c)) for c in center), iv.mpf(0)) +
             iv.sqrt(sum((_iv_exact(iv, q) for q in exact_q), iv.mpf(0)))) / 4
    result = _iv_upper(value)
    return {"status": "pass" if verified and Fraction.from_float(result) <= Fraction(1, 20) else "undecided",
            "upper_mean_absolute_bias": result, "vertices": len(vertices),
            "ellipsoid_center": list(map(float, center)), "ellipsoid_diagonal": qdiag,
            "vertex_containment_verified": verified,
            "method": "16 sign-mixture necessary conditions; exact rational vertices; outward interval ellipsoid bound"}


@dataclass(frozen=True)
class RunCertificate:
    baseline_lower_hours: float
    baseline_upper_hours: tuple[float, ...]
    positive_difference_second_moment_hours2: tuple[float, ...]
    basis: str
    coverage_error: float = 0.0

    def validate(self):
        if not self.basis.strip() or not 0 < self.baseline_lower_hours:
            raise ValueError("运行证书需严格正基线均值下界与依据")
        if len(self.baseline_upper_hours) != 4 or len(self.positive_difference_second_moment_hours2) != 4:
            raise ValueError("运行证书必须覆盖固定4分子")
        if any(not math.isfinite(x) or x < self.baseline_lower_hours for x in self.baseline_upper_hours):
            raise ValueError("基线均值上界无效")
        if any(not math.isfinite(x) or x < 0 for x in self.positive_difference_second_moment_hours2):
            raise ValueError("正成本差二阶矩上界无效")
        if self.coverage_error not in (0.0, 1 / 720):
            raise ValueError("统计运行证书与检验各分配1/720；确定性证书误差为0")


COST_TEST_POINTS = np.asarray([128, 192, 256, 384, 512, 768, 1024, 1536, 2048])


def paired_cost_gate(differences_hours: np.ndarray, certificate: RunCertificate | None,
                     *, precision_confirmed: bool = False) -> dict:

    if not isinstance(precision_confirmed, bool):
        raise ValueError("共同精度确认必须是布尔值，不能用配置字符串替代")
    if certificate is None:
        return {"status": "undecided", "reason": "缺少覆盖实际运行图的时间/尾矩证书"}
    certificate.validate()
    differences = np.asarray(differences_hours, float)
    if not np.isfinite(differences).all():
        return {"status": "undecided", "reason": "成本必须保留完整20个独立组，包括失败"}
    if differences.shape == (4, 5, 2):
        if np.any(differences[..., 0] > differences[..., 1]):
            raise ValueError("配对成本差区间上下界颠倒")

        differences = differences[..., 1]
    if differences.shape != (4, 5) or not np.isfinite(differences).all():
        return {"status": "undecided", "reason": "成本必须保留完整20个独立组，包括失败"}
    iv = _interval_context()
    lower = _iv_exact(iv, certificate.baseline_lower_hours)
    y = []
    for row, upper in zip(differences, certificate.baseline_upper_hours):
        for value in row:
            exact_value = _iv_exact(iv, value)
            y.append(exact_value if value >= 0 else lower / _iv_exact(iv, upper) * exact_value)
    omega = sum((_iv_exact(iv, value) for value in certificate.positive_difference_second_moment_hours2), iv.mpf(0)) / 4
    threshold = 720 if certificate.coverage_error else 360
    scales = [iv.mpf(int(n)) / iv.mpf("232.07944168063895") for n in COST_TEST_POINTS]

    def bet(r):
        terms = []
        for c in scales:
            product = iv.mpf(1)
            for value in y:
                factor = 1 - value / c
                product *= iv.mpf([max(iv.mpf(0).a, factor.a), max(iv.mpf(0).b, factor.b)])
            denominator = 1 - lower * iv.log(_iv_exact(iv, r)) / c + omega / (4 * c * c)
            terms.append(product / denominator ** 20)
        return sum(terms, iv.mpf(0)) / 9

    at_one = bet(1)
    if at_one.a < threshold:
        return {"status": "undecided", "upper_ratio": None, "threshold": threshold,
                "reason": "现有证据不足以判定同精度成本比小于1"}
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if bet(mid).a >= threshold:
            hi = mid
        else:
            lo = mid
    ratio = outward(hi, math.inf)
    statistical_pass = ratio < 1
    return {"status": "pass" if statistical_pass and precision_confirmed else "undecided",
            "statistical_status": "pass" if statistical_pass else "undecided",
            "precision_confirmed": bool(precision_confirmed),
            "reason": None if precision_confirmed else "时间比证据不能替代两方法的共同精度门",
            "upper_ratio": ratio, "threshold": threshold,
            "test_scales": COST_TEST_POINTS.tolist()}


def rejection_moments(n: int, region_probability: float, tilt_acceptance: float) -> dict:
    p, b = region_probability, tilt_acceptance
    if not isinstance(n, (int, np.integer)) or isinstance(n, bool) or n < 1 or not 0 < p <= 1 or not 0 < b <= 1:
        raise ValueError("拒绝采样矩需要正配额和有效概率")
    var_src = n * (1 - b) / b ** 2
    return {"mean_source": n / b, "variance_source": var_src,
            "mean_pre": n / (p * b), "variance_pre": n * (1 - p * b) / (p * b) ** 2,
            "covariance_pre_source": var_src / p}


def rejection_time_moments(n: int, p: float, b: float,
                           pre_seconds: float, source_seconds: float) -> tuple[float, float]:
    if not all(math.isfinite(x) and x >= 0 for x in (pre_seconds, source_seconds)):
        raise ValueError("每事件的时间上界必须非负")
    rejection_moments(n, p, b)
    iv = _interval_context()
    p, b = _iv_exact(iv, p), _iv_exact(iv, b)
    pre, source = _iv_exact(iv, pre_seconds), _iv_exact(iv, source_seconds)
    mean = pre*n/(p*b) + source*n/b
    variance_source = n*(1-b)/(b*b)
    variance = pre**2*n*(1-p*b)/(p*b)**2 + source**2*variance_source + 2*pre*source*variance_source/p
    return _iv_upper(mean), _iv_upper(variance + mean*mean)


def exponential_time_moments(t0: float, scale: float) -> tuple[float, float]:
    if not all(math.isfinite(x) and x >= 0 for x in (t0, scale)):
        raise ValueError("尾界参数必须非负")
    iv = _interval_context()
    t0, scale = _iv_exact(iv, t0), _iv_exact(iv, scale)
    return _iv_upper(t0+scale), _iv_upper(t0*t0 + 2*t0*scale + 2*scale*scale)


def graph_time_upper(node_moments: Iterable[tuple[float, float]]) -> tuple[float, float]:

    values = list(node_moments)
    if any(not math.isfinite(mean) or not math.isfinite(second) or mean < 0 or second < 0 for mean, second in values):
        raise ValueError("节点时间矩不一致")
    if not values:
        return 0., 0.
    iv = _interval_context()
    mean = sum((_iv_exact(iv, min(value, _iv_upper(iv.sqrt(_iv_exact(iv, second)))))
                for value, second in values), iv.mpf(0))
    second = sum((iv.sqrt(_iv_exact(iv, value)) for _, value in values), iv.mpf(0))**2
    return _iv_upper(mean), _iv_upper(second)


def summarize_panel(records: list[dict], references: dict, *, molecules=("F1", "F2", "F3", "F4"),
                    groups=5, batches=4) -> dict:

    if len(set(molecules)) != len(molecules) or not molecules or groups < 1 or batches < 1:
        raise ValueError("面板设计需非空、互异分子以及正的组数和批数")
    keys = [(m, g, b, a) for m in molecules for g in range(groups) for b in range(batches) for a in ("ss", "mv")]
    key_set = set(keys)
    index = {}
    for row in records:
        key = (row["molecule"], row["group"], row["batch"], row["method"])
        if key in index:
            raise ValueError(f"重复生产记录：{key}")
        if key not in key_set:
            raise ValueError(f"生产记录不属于冻结面板：{key}")
        index[key] = row
    missing = [key for key in keys if key not in index]
    failed = [key for key in keys if key in index and index[key].get("status") != "complete"]
    if missing or failed:
        return {"status": "undecided", "missing": missing, "failed": failed,
                "observed_records": len(records), "expected_records": len(keys),
                "reason": "完整面板含缺失/失败，不计算成功条件均值"}
    methods, unresolved = {}, []

    def finite(value):
        return isinstance(value, (int, float, np.number)) and math.isfinite(value)

    for method in ("ss", "mv"):
        by_molecule = {}
        for molecule in molecules:
            if molecule not in references:
                return {"status": "undecided", "reason": f"缺少 {molecule} 独立参考"}
            reference = references[molecule]
            rows = [index[(molecule, g, b, method)] for g in range(groups) for b in range(batches)]
            required = ["p512", "f512", "risk"]
            if any(not finite(row.get(field)) for row in rows for field in required):
                return {"status": "undecided", "reason": f"{molecule}/{method} 的512点终点或风险不完整"}
            p, f = reference.get("p"), reference.get("free_energy")
            if not finite(p) or not 0 < p < 1 or not finite(f):
                return {"status": "undecided", "reason": f"{molecule} 独立参考无有效布居或自由能"}
            if any(not 0 < row["p512"] < 1 for row in rows):
                return {"status": "incompatible", "reason": "正配额、正权重的布居估计必须严格介于0和1"}
            star_available = all(finite(row.get(field)) for row in rows for field in ("pstar", "fstar"))
            halfwidth_available = all(finite(row.get("halfwidth")) for row in rows)
            time_available = star_available and all(finite(row.get("wall_hours")) for row in rows)
            if star_available and any(not 0 < row["pstar"] < 1 for row in rows):
                return {"status": "incompatible", "reason": "n* 的布居估计越出正权重范围"}
            if any(finite(row.get("halfwidth")) and row["halfwidth"] < 0 for row in rows):
                return {"status": "incompatible", "reason": "区间半宽不能为负"}
            if any(finite(row.get("wall_hours")) and row["wall_hours"] < 0 for row in rows):
                return {"status": "incompatible", "reason": "部署墙钟不能为负"}
            for endpoint, available in (("nstar", star_available), ("halfwidth", halfwidth_available), ("time", time_available)):
                if not available:
                    unresolved.append(f"{molecule}/{method}/{endpoint}")
            by_molecule[molecule] = {
                "molecule_label": molecule_label(molecule),
                "risk": float(np.mean([r["risk"] for r in rows])),
                "mse512": float(np.mean([(r["p512"] - p) ** 2 for r in rows])),
                "mse_star": float(np.mean([(r["pstar"] - p) ** 2 for r in rows])) if star_available else None,
                "signed_bias_star": float(np.mean([r["fstar"] - f for r in rows])) if star_available else None,
                "expected_halfwidth_point": float(np.mean([r["halfwidth"] for r in rows])) if halfwidth_available else None,
                "expected_time_hours_point": float(np.mean([r["wall_hours"] for r in rows])) if time_available else None,
            }
        methods[method] = {"molecules": by_molecule}
        for name in ("risk", "mse512", "mse_star"):
            values = [v[name] for v in by_molecule.values()]
            methods[method][name] = float(np.mean(values)) if all(v is not None for v in values) else None
        signed_bias = [v["signed_bias_star"] for v in by_molecule.values()]
        methods[method]["mean_absolute_bias_star"] = float(np.mean([abs(v) for v in signed_bias])) if all(v is not None for v in signed_bias) else None
    ratios = {}
    for field in ("risk", "mse512"):
        denominator = methods["ss"][field]
        ratios[field] = methods["mv"][field] / denominator if denominator > 0 else None
    ss_times = [methods["ss"]["molecules"][m]["expected_time_hours_point"] for m in molecules]
    mv_times = [methods["mv"]["molecules"][m]["expected_time_hours_point"] for m in molecules]
    ratios["equal_precision_cost"] = (float(np.exp(np.mean(np.log(np.asarray(mv_times) / np.asarray(ss_times)))))
                                      if all(value is not None and value > 0 for value in ss_times + mv_times) else None)
    return {"status": "equal_budget_point_estimates_complete" if unresolved else "point_estimates_complete",
            "methods": methods, "ratios": ratios, "unresolved_endpoints": unresolved,
            "formal_gates": "需联合参考、常数、全状态范围与时间证书后单独反演；点值不代表通过"}
