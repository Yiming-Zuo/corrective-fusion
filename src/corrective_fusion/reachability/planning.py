from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Mapping, Sequence
import math

import numpy as np

from ..mechanism.intervals import Interval as I, as_interval, isum, down, up
from ..physical.calibration import folds_by_region
from ..physical.estimation import PLAN_Z, PRODUCTION_MENU, REGIONAL_AMPLITUDES, RT
from ..molecules import molecule_id


def _interval(value):
    if isinstance(value, I):
        return value
    if isinstance(value, Mapping):
        return I(float(value["lo"]), float(value["hi"]))
    if np.ndim(value) == 0:
        return as_interval(value)
    return I(float(value[0]), float(value[1]))


def _finite(value):
    return math.isfinite(value.lo) and math.isfinite(value.hi)


def _positive_part(value):
    return I(max(0., value.lo), max(0., value.hi))


def _maximum(values):
    values = tuple(values)
    return I(max(value.lo for value in values), max(value.hi for value in values))


def _abs(value):
    return I(0. if value.contains(0.) else min(abs(value.lo), abs(value.hi)),
             max(abs(value.lo), abs(value.hi)))


def _gamma(operations):
    error = operations * np.finfo(float).eps
    return up(error / (1 - error)) if error < 1 else math.inf


def _array_bounds(values, shape=None):
    values = np.asarray(values, dtype=float)
    if values.ndim < 1 or values.shape[-1] != 2 or (shape is not None and values.shape != shape):
        raise ValueError("原始区间数组须以[下界,上界]为末维")
    if not np.isfinite(values).all() or np.any(values[..., 0] > values[..., 1]):
        raise ValueError("原始区间数组包含无效或非有限范围")
    return values


@dataclass(frozen=True)
class CandidateBox:
    feature_bounds: np.ndarray
    alpha_bounds: np.ndarray
    fold_alpha_bounds: np.ndarray
    quotas: tuple[int, ...]
    is_base: bool = False
    mode: str = "coefficient_box"

    def __post_init__(self):
        phi = _array_bounds(self.feature_bounds)
        if phi.ndim != 3 or np.max(np.abs(phi), initial=0.) > 1:
            raise ValueError("原始有界特征须为[N,D,2]且位于[-1,1]")
        dimension = phi.shape[1]
        alpha = _array_bounds(self.alpha_bounds, (dimension, 2))
        folds = _array_bounds(self.fold_alpha_bounds, (4, dimension, 2))
        if self.mode not in ("fixed", "coefficient_box", "full_l1", "base"):
            raise ValueError("未知候选区间语义")
        quotas = tuple(self.quotas)
        if not quotas or len(set(quotas)) != len(quotas) or any(
                not isinstance(k, (int, np.integer)) or isinstance(k, bool) or k not in range(1, 8) for k in quotas):
            raise ValueError("须保留明确的正k/8配额")
        for row in (alpha, *folds):
            minimum = sum(min(abs(lo), abs(hi)) if lo * hi > 0 else 0. for lo, hi in row)
            if minimum > 2:
                raise ValueError("系数盒与论文L1球没有交集")
            if self.mode == "fixed":
                if np.any(row[:, 0] != row[:, 1]):
                    raise ValueError("固定候选不能混入未说明的系数区间")
                norm = sum((Fraction.from_float(abs(float(x))) for x in row[:, 0]), Fraction(0))
                if norm > 2:
                    raise ValueError("固定候选不在论文L1球内")
        if self.is_base and (dimension or self.mode != "base"):
            raise ValueError("base必须保留无拟合、零维特征的原规则")
        if self.mode == "full_l1" and (self.is_base or np.any(alpha != [-2., 2.]) or np.any(folds != [-2., 2.])):
            raise ValueError("全L1包络不能缩小系数半径或固定观测折")
        object.__setattr__(self, "feature_bounds", phi)
        object.__setattr__(self, "alpha_bounds", alpha)
        object.__setattr__(self, "fold_alpha_bounds", folds)
        object.__setattr__(self, "quotas", quotas)

    @classmethod
    def fixed(cls, feature_bounds, alpha, fold_alpha, quota_k):
        alpha, folds = np.asarray(alpha, float), np.asarray(fold_alpha, float)
        return cls(feature_bounds, np.stack((alpha, alpha), axis=-1),
                   np.stack((folds, folds), axis=-1), (int(quota_k),), mode="fixed")

    @classmethod
    def full_l1(cls, feature_bounds, quotas=tuple(range(1, 8))):
        dimension = np.asarray(feature_bounds).shape[1]
        return cls(feature_bounds, np.tile([-2., 2.], (dimension, 1)),
                   np.tile([-2., 2.], (4, dimension, 1)), tuple(quotas), mode="full_l1")

    @classmethod
    def base(cls, row_count, quotas=tuple(range(1, 8))):
        return cls(np.empty((row_count, 0, 2)), np.empty((0, 2)),
                   np.empty((4, 0, 2)), tuple(quotas), is_base=True, mode="base")

    def tilts(self, fold=None):
        if self.is_base or self.feature_bounds.shape[1] == 0:
            return [I(0., 0.) for _ in self.feature_bounds]
        coefficients = self.alpha_bounds if fold is None else self.fold_alpha_bounds[fold]
        dimension = len(coefficients)
        result = []
        for row in self.feature_bounds:
            amplitude = float(np.max(np.abs(row)))

            arithmetic = up(2 * amplitude * _gamma(2 * dimension))
            structural = up(2 * amplitude + arithmetic)
            if self.mode == "full_l1":
                result.append(I(-structural, structural))
                continue
            value = isum(I(*a) * I(*feature) for a, feature in zip(coefficients, row))
            value = I(down(value.lo - arithmetic), up(value.hi + arithmetic))
            result.append(value.intersect(I(-structural, structural)))
        return result

    def fold_distance(self, fold):
        if self.is_base:
            return I(0., 0.)
        if self.mode == "full_l1":
            return I(0., up(4 * (1 + _gamma(2 * len(self.alpha_bounds)))))
        difference = isum(_abs(I(*left) - I(*right))
                          for left, right in zip(self.alpha_bounds, self.fold_alpha_bounds[fold]))
        arithmetic = up(4 * _gamma(2 * len(self.alpha_bounds)))
        return I(max(0., down(difference.lo - arithmetic)),
                 min(up(4 + arithmetic), up(difference.hi + arithmetic)))


@dataclass(frozen=True)
class PlanningLook:
    index: int
    base: Mapping
    candidate: Mapping | None = None


def _certificate_box(record):
    required = ("mean_bounds", "ci_lower_bounds", "ci_upper_bounds")
    if any(key not in record or len(record[key]) != 2 for key in required):
        raise ValueError("规划查看须来自两区原始point常数及CI端点区间")
    values = {key: tuple(_interval(value) for value in record[key]) for key in required}
    if any(not _finite(value) for row in values.values() for value in row):
        raise ValueError("正常数查看含非有限区间")
    status = record.get("possible_status")
    if isinstance(status, str):
        status = (status,)
    if not status:
        raise ValueError("须保留bank证书可能的不相容/失败状态")
    statuses = set(status)


    positive = all(value.lo > 0 for row in values.values() for value in row)
    possibly_positive = all(value.hi > 0 for row in values.values() for value in row)
    result = {**values, "statuses": statuses, "valid_always": positive and statuses == {"ok"},
              "valid_possible": possibly_positive and "ok" in statuses, "eb_relation_used": False}
    if not positive:
        result["point_error"] = I(0., math.inf)
        result["point_gate_always"] = False
        result["point_gate_possible"] = result["valid_possible"]
        return result
    mean, low, high = (values[key] for key in required)
    if any(low[r].lo > high[r].hi or mean[r].lo > high[r].hi or mean[r].hi < low[r].lo for r in (0, 1)):
        result.update(valid_always=False, valid_possible=False)

    ratios = (mean[0] / mean[1], low[0] / high[1], high[0] / low[1])
    if any(value.lo <= 0 or not _finite(value) for value in ratios):
        result.update(point_error=I(0., math.inf), point_gate_always=False,
                      point_gate_possible=result["valid_possible"],
                      native_numeric_status="log_ratio_not_separated")
        return result
    log_point, lower_raw, upper_raw = (value.log() for value in ratios)
    lower = I(down(lower_raw.lo), down(lower_raw.hi))
    upper = I(up(upper_raw.lo), up(upper_raw.hi))
    error = _positive_part(_maximum((log_point - lower, upper - log_point)))
    result.update(point_error=error, point_gate_always=result["valid_always"] and error.hi <= .002,
                  point_gate_possible=result["valid_possible"] and error.lo <= .002)
    return result


def _sample_moments(values):
    if len(values) < 2:
        raise ValueError("规划矩及每个折须至少两行")
    mean = isum(values) / len(values)
    variance = isum((value - mean).square() for value in values) / (len(values) - 1)
    return mean, _positive_part(variance)


def ratio_upper_box(log_values, tilts):

    logs, tilts = tuple(map(_interval, log_values)), tuple(map(_interval, tilts))
    if len(logs) != len(tilts) or len(logs) < 2:
        raise ValueError("原始规划行与tilt不匹配")
    if (all(value.lo == value.hi == logs[0].lo for value in logs)
            and all(value.lo == value.hi == 0 for value in tilts)):

        return {"ratio": I(1., 1.), "standard_error": I(0., 0.), "upper": I(1., 1.),
                "status": "bounded", "native_numeric_status": "exact_constant_rows"}
    shift = max(value.hi for value in logs)
    weights = [(value - shift).exp() for value in logs]
    second = [value.square() * tilt.exp() for value, tilt in zip(weights, tilts)]
    mean = isum(weights) / len(weights)
    mean_second = isum(second) / len(second)
    if mean.lo <= 0 or not all(_finite(value) for value in (*weights, *second, mean, mean_second)):
        return {"ratio": I(0., math.inf), "standard_error": I(0., math.inf),
                "upper": I(0., math.inf), "status": "positive_moment_not_separated"}
    ratio = mean_second / mean.square()

    floor = I(min(value.lo for value in tilts), min(value.lo for value in tilts)).exp().lo
    if all(value.lo == value.hi == 0 for value in tilts):
        floor = 1.
    g1, g2 = -2 * mean_second / (mean.square() * mean), 1 / mean.square()
    influences = [g1 * (x - mean) + g2 * (y - mean_second) for x, y in zip(weights, second)]
    variance = isum(value.square() for value in influences) / (len(weights) * (len(weights) - 1))
    se = _positive_part(variance).sqrt()
    upper = ratio + PLAN_Z * se
    return {"ratio": ratio, "standard_error": se, "upper": upper,
            "mathematical_cauchy_lower": floor, "native_numeric_status": "outward_arithmetic_enclosure",
            "status": "bounded" if _finite(upper) else "arithmetic_range_unresolved"}


def _poly_point(value, p, q):
    value = _interval(value)
    left, right = I(1., 1.), I(1., 1.)
    for _ in range(p):
        left *= value
    for _ in range(q):
        right *= 1 - value
    return _positive_part(left * right)


def _maximum_polynomial(low, high, p, q):

    a, b = max(0., low.lo), min(1., high.hi)
    critical = I(float(p), float(p)) / (p + q)
    candidates = [_poly_point(a, p, q), _poly_point(b, p, q)]
    if a <= critical.hi and b >= critical.lo:
        candidates.append(_poly_point(critical, p, q))
    upper = max(value.hi for value in candidates)
    lower = max(min(_poly_point(endpoint.lo, p, q).lo, _poly_point(endpoint.hi, p, q).lo)
                for endpoint in (low, high))
    common_low, common_high = max(0., low.hi), min(1., high.lo)
    if common_low <= common_high:
        inner = [_poly_point(common_low, p, q), _poly_point(common_high, p, q)]
        if common_low <= critical.lo and common_high >= critical.hi:
            inner.append(_poly_point(critical, p, q))
        lower = max(lower, max(value.lo for value in inner))
    return I(max(0., lower), max(0., upper))


def _population_working_box(logs, region, base):
    if any(value.lo <= 0 for value in (*base["ci_lower_bounds"], *base["ci_upper_bounds"])):
        return I(0., 1.), I(0., 1.)
    shift = max(value.hi for value in logs)
    masses = []
    for r in (0, 1):
        values = [(value - shift).exp() for value, current in zip(logs, region) if current == r]
        mean, variance = _sample_moments(values)
        radius = PLAN_Z * (variance / len(values)).sqrt()
        masses.append((_positive_part(mean - radius) * base["ci_lower_bounds"][r],
                       (mean + radius) * base["ci_upper_bounds"][r]))
    denominator_low = masses[0][0] + masses[1][1]
    denominator_high = masses[0][1] + masses[1][0]
    if denominator_low.lo <= 0 or denominator_high.lo <= 0:
        return I(0., 1.), I(0., 1.)
    low, high = masses[0][0] / denominator_low, masses[0][1] / denominator_high
    return (I(max(0., low.lo), min(1., low.hi)), I(max(0., high.lo), min(1., high.hi)))


def _planning_constants(molecule, numerical_error, rt):
    molecule = molecule_id(molecule)
    if (molecule not in REGIONAL_AMPLITUDES or not math.isfinite(numerical_error)
            or numerical_error < 0 or not math.isfinite(rt) or rt <= 0):
        raise ValueError("须使用登记分子及有限非负数值误差")
    amplitudes = [I(value, value) for value in REGIONAL_AMPLITUDES[molecule]]
    r_m = (2 * (isum(value.square() for value in amplitudes) / 3) * (I(4., 4.) / .0225).log() / 384).sqrt()
    z = (I(.002, .002) + 2 * numerical_error / I(rt, rt)) / 4

    exponential = (2 * z).exp()
    epsilon = (exponential - 1) / (exponential + 1)
    return r_m, epsilon


def planning_box(log_v_bounds, region, sample_ids, candidate: CandidateBox,
                 looks: Sequence[PlanningLook], *, molecule, menu=PRODUCTION_MENU,
                 numerical_error=.002, rt=RT):

    raw = _array_bounds(log_v_bounds)
    if raw.ndim != 2 or raw.shape[1] != 2:
        raise ValueError("log(fH/qpre)须为逐行[N,2]原始区间")
    region, identifiers = np.asarray(region), np.asarray(sample_ids)
    if len(region) != len(raw) or len(identifiers) != len(raw) or not np.isin(region, (0, 1)).all():
        raise ValueError("逐行区域/样本标识不匹配")
    if len(np.unique(identifiers)) != len(raw) or len(candidate.feature_bounds) != len(raw):
        raise ValueError("样本标识重复或特征不属于同一批行")
    folds = folds_by_region(region, identifiers)
    if tuple(menu) != tuple(PRODUCTION_MENU):
        raise ValueError("可达性验证保留论文完整11值菜单")
    if not looks or [look.index for look in looks] != list(range(len(looks))) or len(looks) > 5:
        raise ValueError("校准查看须按0开始的原顺序连续提供，最多五次")
    logs = [I(*row) for row in raw]
    all_tilts = [candidate.tilts()] + [candidate.tilts(f) for f in range(4)]
    moments = []
    for r in (0, 1):
        regional = []
        for position in range(5):
            indices = [i for i in range(len(raw)) if region[i] == r and (position == 0 or folds[i] == position - 1)]
            value = ratio_upper_box([logs[i] for i in indices], [all_tilts[position][i] for i in indices])
            distance = I(0., 0.) if position == 0 else candidate.fold_distance(position - 1)
            transfer = I(1., 1.) if distance.lo == distance.hi == 0 else distance.exp()
            transferred = value["upper"] if transfer.lo == transfer.hi == 1 else transfer * value["upper"]
            regional.append({**value, "transferred_upper": transferred,
                             "fold": None if position == 0 else position - 1, "row_count": len(indices),
                             "transfer": transfer})
        moments.append(regional)
    r_m, epsilon = _planning_constants(molecule, numerical_error, rt)
    look_bounds = []
    for look in looks:
        base = _certificate_box(look.base)
        selected = base if candidate.is_base else _certificate_box(look.candidate or {})
        gate_always = base["point_gate_always"] and selected["point_gate_always"]
        gate_possible = base["point_gate_possible"] and selected["point_gate_possible"]
        kappa, failure_possible, failure_certain = [], False, False
        for r in (0, 1):
            ratio = _maximum(item["transferred_upper"] for item in moments[r])
            z_upper = I(1., 1.) if candidate.is_base else selected["ci_upper_bounds"][r] / base["ci_lower_bounds"][r]
            mismatch = z_upper * ratio - 1
            if candidate.is_base and ratio.lo == ratio.hi == 1:
                mismatch = I(0., 0.)
            failure_possible |= mismatch.lo < 0 or not _finite(mismatch)
            failure_certain |= mismatch.hi < 0
            kappa.append(mismatch)
        moment_bounded = all(item["status"] == "bounded" for rows in moments for item in rows)
        failure_possible |= not moment_bounded
        p_low, p_high = _population_working_box(logs, region, base)
        h_plan = rt * (2 * r_m + base["point_error"]) + 2 * numerical_error
        by_quota = {}
        for k in candidate.quotas:
            rows, possible_first, preceding_can_fail = [], [], True
            for n in menu:
                a, b = _positive_part(kappa[0]) / (n * k / 8), _positive_part(kappa[1]) / (n * (8 - k) / 8)
                variance = (a + b) * _maximum_polynomial(p_low, p_high, 2, 2)
                bias = _maximum((b * _maximum_polynomial(p_low, p_high, 1, 2),
                                 a * _maximum_polynomial(p_low, p_high, 2, 1)))
                mse = ((variance + (bias + .001).square()).sqrt() + epsilon).square()
                free = rt * _maximum((a, b)) / 2 + rt * .002 + 2 * numerical_error
                finite = all(_finite(value) for value in (mse, free, h_plan))
                possible = gate_possible and not failure_certain and mse.lo <= .0004 and free.lo <= .05 and h_plan.lo <= .15
                planning_certain = not failure_possible and finite and mse.hi <= .0004 and free.hi <= .05 and h_plan.hi <= .15
                certain = gate_always and planning_certain
                if preceding_can_fail and possible:
                    possible_first.append(n)

                if planning_certain:
                    preceding_can_fail = False
                rows.append({"n": n, "mse_plan": mse.to_list(), "free_energy_bias_plan": free.to_list(),
                             "half_width_proxy": h_plan.to_list(), "qualifies_possible": bool(possible),
                             "qualifies_always": bool(certain), "planning_thresholds_always": bool(planning_certain)})
            by_quota[str(k)] = {"rows": rows, "possible_first_nstar": possible_first,
                                "possible_no_nstar": bool(not gate_always or preceding_can_fail)}
        look_bounds.append({"look": look.index, "point_gate_always": bool(gate_always),
            "point_gate_possible": bool(gate_possible), "base_point_error": base["point_error"].to_list(),
            "candidate_point_error": selected["point_error"].to_list(),
            "kappa_bounds": [value.to_list() for value in kappa],
            "population_lower_endpoint": p_low.to_list(), "population_upper_endpoint": p_high.to_list(),
            "planning_moment_failure_possible": bool(failure_possible),
            "planning_moment_failure_certain": bool(failure_certain), "by_quota": by_quota})
    successes, outcomes = [], {}
    for k in candidate.quotas:
        surviving = True
        choices = []
        for look in look_bounds:
            outcome = look["by_quota"][str(k)]
            if surviving:
                choices.extend({"look": look["look"], "n_star": n, "quota_k": k}
                               for n in outcome["possible_first_nstar"])
            surviving &= outcome["possible_no_nstar"]
        if surviving and len(looks) < 5:
            choices.extend({"look": look, "n_star": n, "quota_k": k}
                           for look in range(len(looks), 5) for n in menu)
        outcomes[str(k)] = {"possible_no_nstar": bool(surviving), "possible_first_successes": choices}
        successes.extend(choices)
    possible_none = any(row["possible_no_nstar"] for row in outcomes.values())
    return {"scope": "sample_size_planning", "candidate_enclosure": candidate.mode,
            "covers_unobserved_coefficients": candidate.mode == "full_l1",
            "fixed_candidate_only": candidate.mode == "fixed", "quotas": list(candidate.quotas),
            "possible_nstar": sorted({item["n_star"] for item in successes}),
            "possible_first_successes": successes, "possible_no_nstar": possible_none,
            "all_paths_have_nstar": not possible_none,
            "all_paths_no_nstar": possible_none and not successes and len(looks) == 5,
            "status": "certified_total_on_input_box" if not possible_none else "no_nstar_on_input_box" if not successes and len(looks) == 5 else "unresolved",
            "look_coverage": "all_five" if len(looks) == 5 else "unprocessed_looks_retained",
            "bounds": look_bounds, "by_quota": outcomes,
            "raw_moment_bounds": [[{key: value.to_list() if isinstance(value, I) else value for key, value in item.items()}
                                   for item in rows] for rows in moments],
            "meaning": "仅覆盖所给原始行及常数盒；上层须证明全X/B、候选形成和数值分支覆盖"}
