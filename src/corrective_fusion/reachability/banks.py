from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
import math
from typing import Mapping, Sequence

import numpy as np

from ..mechanism.intervals import Interval as I, as_interval, down, up, hull, isum


def interval(value):
    if isinstance(value, I):
        return value
    if isinstance(value, (tuple, list, np.ndarray)) and len(value) == 2:
        return I(float(value[0]), float(value[1]))
    return as_interval(value)


def _finite(value, name):
    value = interval(value)
    if not math.isfinite(value.lo) or not math.isfinite(value.hi):
        raise ValueError(f"{name} 需要有限原始范围")
    return value


def _fraction_interval(value):
    value = Fraction(value)
    point = float(value)
    return I(down(point) if Fraction.from_float(point) > value else point,
             up(point) if Fraction.from_float(point) < value else point)


def _mask(possibilities, region):
    return I(float(possibilities == (region,)), float(region in possibilities))


def _max_linear(value):

    a, b = -value / 12, value / 6
    lower = 0. if value.contains(0.) else min(max(a.lo, b.lo), max(a.hi, b.hi))
    return I(max(0., lower), max(a.hi, b.hi))


@dataclass(frozen=True)
class JointPairCell:
    box: tuple
    regions: tuple
    log_pre: tuple
    tilt: tuple
    inside_boxes: tuple
    cell_id: str = ""
    exact_box: tuple | None = None

    def __post_init__(self):
        box = tuple(_finite(x, "Uniform 输入盒") for x in self.box)
        if not box or any(x.width <= 0 for x in box):
            raise ValueError("联合原始输入须为 [0,1]^d 内正体积盒")
        exact = (tuple((Fraction.from_float(axis.lo), Fraction.from_float(axis.hi)) for axis in box)
                 if self.exact_box is None else tuple((Fraction(row[0]), Fraction(row[1])) for row in self.exact_box))
        if len(exact) != len(box) or any(low < 0 or high > 1 or low >= high for low, high in exact):
            raise ValueError("精确 Uniform 盒须为 [0,1]^d 内正体积盒")
        if any(Fraction.from_float(axis.lo) > low or Fraction.from_float(axis.hi) < high
               for axis, (low, high) in zip(box, exact)):
            raise ValueError("数值 Uniform 区间未向外包含精确盒")
        box = tuple(I(max(0., axis.lo), min(1., axis.hi)) for axis in box)
        if len(self.regions) != 2 or len(self.log_pre) != 2 or len(self.tilt) != 2 or len(self.inside_boxes) != 2:
            raise ValueError("每个 Uniform 盒必须一起保留 G(U) 与 G(1-U)")
        regions = tuple(tuple(sorted(set(row if isinstance(row, (tuple, list, set, frozenset, np.ndarray)) else (row,))))
                        for row in self.regions)
        if any(not row or not set(row).issubset({-1, 0, 1}) for row in regions):
            raise ValueError("区域集合只允许非法点/C/O")
        if any(not isinstance(value, (int, np.integer)) or isinstance(value, bool) for row in regions for value in row):
            raise ValueError("区域代码必须是整数")
        log_pre = tuple(interval(x) for x in self.log_pre)
        if any(not math.isfinite(x.lo) or math.isnan(x.hi) for x in log_pre):
            raise ValueError("log q_pre 需要有限下界；未知上界允许为正无穷")
        tilt = tuple(_finite(x, "alpha dot phi") for x in self.tilt)
        inside = tuple(tuple(_finite(x, "内盒指示") for x in row) for row in self.inside_boxes)
        if any(len(row) != 2 for row in inside) or any(x.lo not in (0., 1.) or x.hi not in (0., 1.) for row in inside for x in row):
            raise ValueError("内盒指示必须为 0、1 或 [0,1]")
        for point in range(2):
            for region in (0, 1):
                indicator = inside[point][region]
                if indicator.hi > 0 and region not in regions[point]:
                    raise ValueError("内盒不属于相应区域")
                if indicator.lo == 1 and regions[point] != (region,):
                    raise ValueError("确定内盒命中必须具有确定区域")
        object.__setattr__(self, "box", box)
        object.__setattr__(self, "exact_box", exact)
        object.__setattr__(self, "regions", regions)
        object.__setattr__(self, "log_pre", log_pre)
        object.__setattr__(self, "tilt", tilt)
        object.__setattr__(self, "inside_boxes", inside)

    @property
    def volume(self):
        value = Fraction(1)
        for low, high in self.exact_box:
            value *= high - low
        return value

    def quadratic(self):
        return tuple((axis - .5).square() - I(1., 1.) / 12 for axis in self.box)


@dataclass(frozen=True)
class JointPairPartition:
    cells: tuple[JointPairCell, ...]
    certificate_id: str
    source_binding: Mapping = field(default_factory=dict)

    def __post_init__(self):
        cells = tuple(self.cells)
        if not cells or not self.certificate_id.strip() or not self.source_binding:
            raise ValueError("需要完整联合分区及其原始函数身份绑定")
        dimension = len(cells[0].box)
        if any(len(cell.box) != dimension for cell in cells):
            raise ValueError("联合分区的 Uniform 维数不一致")
        for i, first in enumerate(cells):
            for second in cells[i + 1:]:
                if all(min(a[1], b[1]) > max(a[0], b[0]) for a, b in zip(first.exact_box, second.exact_box)):
                    raise ValueError("Uniform 盒内部重叠，不能重复计算其概率")
        if sum((cell.volume for cell in cells), Fraction(0)) != 1:
            raise ValueError("联合分区必须覆盖整个 Uniform 输入立方体，不能删除不利质量")
        for first in cells:
            reflected = [(Fraction(1) - high, Fraction(1) - low) for low, high in first.exact_box]
            for second in cells:
                if all(min(a[1], b[1]) > max(a[0], b[0]) for a, b in zip(reflected, second.exact_box)):
                    for point in range(2):
                        opposite = 1 - point
                        if (not set(first.regions[point]).intersection(second.regions[opposite])
                                or first.log_pre[point].intersect(second.log_pre[opposite]) is None
                                or first.tilt[point].intersect(second.tilt[opposite]) is None
                                or any(a.intersect(b) is None for a, b in zip(first.inside_boxes[point], second.inside_boxes[opposite]))):
                            raise ValueError("联合原始范围与 U/1-U 互换关系矛盾")
        object.__setattr__(self, "cells", cells)

    @property
    def dimension(self):
        return len(self.cells[0].box)

    def coverage(self):
        return {"domain": "full_uniform_cube", "dimension": self.dimension,
                "cell_count": len(self.cells), "covered_probability": "1",
                "cell_probabilities": [str(cell.volume) for cell in self.cells],
                "exact_boxes": [[[str(low), str(high)] for low, high in cell.exact_box] for cell in self.cells],
                "antithetic_points_kept_joint": True,
                "boundary_contract": "continuous_uniform_zero_measure_boundaries",
                "native_discrete_uniform_coverage_proved": False,
                "certificate_id": self.certificate_id, "source_binding": dict(self.source_binding)}


@dataclass(frozen=True)
class PositiveBankRecipe:
    domain_volume: object
    inner_volumes: tuple
    alpha_norm: object

    def __post_init__(self):
        volume = Fraction(self.domain_volume)
        inner = tuple(Fraction(v) for v in self.inner_volumes)
        radius = _finite(self.alpha_norm, "系数 L1 范数")
        if volume <= 0 or len(inner) != 2 or min(inner) <= 0 or sum(inner) > volume:
            raise ValueError("需要位于同一总盒中的两个不相交正体积内盒")
        if radius.lo < 0 or radius.hi > 2:
            raise ValueError("常数倾斜范数必须保持在 [0,2]")
        object.__setattr__(self, "domain_volume", volume)
        object.__setattr__(self, "inner_volumes", inner)
        object.__setattr__(self, "alpha_norm", radius)

    def fields(self):

        ell = (-self.alpha_norm).exp() * .02 / _fraction_interval(self.domain_volume)
        ell = I(max(0., float(np.nextafter(ell.lo, 0.))), ell.hi)
        floors = tuple(ell * _fraction_interval(v) for v in self.inner_volumes)
        if any(value.lo <= 0 for value in floors):
            raise ValueError("当前数值精度不能保持严格正内盒 floor")
        errors = tuple(up(max(np.nextafter(0., 1.), np.finfo(float).eps * value.hi)) for value in floors)
        return ell, floors, errors


def pair_residual_enclosure(cell: JointPairCell, recipe: PositiveBankRecipe):
    ell, floors, _ = recipe.fields()
    tilt = tuple(value.intersect(I(-recipe.alpha_norm.hi, recipe.alpha_norm.hi)) for value in cell.tilt)
    if any(value is None for value in tilt):
        raise ValueError("原始 tilt 范围没有满足已绑定的 L1/特征合同")
    wide_lower = .02 / _fraction_interval(recipe.domain_volume)
    if any(log_pre.hi < wide_lower.log().lo for log_pre in cell.log_pre):
        raise ValueError("q_pre 原始范围与筛选前2%宽覆盖下界矛盾")
    log_pre = tuple(I(max(value.lo, wide_lower.log().lo), value.hi) for value in cell.log_pre)
    residuals, mathematical_residuals = [], []
    native_tolerance = up(64 * np.finfo(float).eps * recipe.alpha_norm.exp().hi)
    for region in (0, 1):
        contributions, mathematical = [], []
        for point in range(2):
            g = _mask(cell.regions[point], region) * (-tilt[point]).exp()
            g0 = ell * cell.inside_boxes[point][region] * (-log_pre[point]).exp()
            g0 = I(max(0., g0.lo), max(0., g0.hi))
            if g0.lo > g.hi:
                raise ValueError("原始范围与 g0≤g 矛盾")
            difference = g - g0

            mathematical.append(I(max(0., difference.lo), max(0., min(difference.hi, recipe.alpha_norm.exp().hi))))

            contributions.append(I(max(-native_tolerance, down(difference.lo - native_tolerance)),
                                   up(min(difference.hi + native_tolerance, recipe.alpha_norm.exp().hi + native_tolerance))))
        residuals.append(isum(contributions) / 2)
        mathematical_residuals.append(isum(mathematical) / 2)
    return {"Y": tuple(residuals), "Y_mathematical": tuple(mathematical_residuals),
            "Q": cell.quadratic(), "floor": floors,
            "native_residual_tolerance_upper": native_tolerance}


def _inner_control_integrals(partition, recipe):

    ell, floors, _ = recipe.fields()
    values = []
    for region in (0, 1):
        terms = []
        for cell in partition.cells:
            paired = isum(ell * cell.inside_boxes[point][region] * (-cell.log_pre[point]).exp()
                          for point in range(2)) / 2
            terms.append(_fraction_interval(cell.volume) * paired)
        bound = isum(terms)
        if bound.intersect(floors[region]) is None:
            raise ValueError("联合分区排除了内盒控制的精确积分 a_R")
        values.append(bound)
    return tuple(values)


def _selected_cells(partition, choices):
    if choices is None:
        return partition.cells
    if any(not isinstance(index, (int, np.integer)) or isinstance(index, bool) or not 0 <= index < len(partition.cells) for index in choices):
        raise ValueError("原始输入盒索引不属于联合分区")
    cells = tuple(partition.cells[index] for index in choices)
    if not cells:
        raise ValueError("不能以空优化/证书行构造 bank")
    return cells


def _control_enclosure(partition, recipe, optimization_cells):
    cells = _selected_cells(partition, optimization_cells)
    raw = [pair_residual_enclosure(cell, recipe) for cell in cells]
    coefficients = []
    for axis in range(partition.dimension):
        row = []
        for region in (0, 1):
            products = [item["Y"][region] * item["Q"][axis] for item in raw]
            mean = hull(products) if optimization_cells is None else isum(products) / len(products)
            row.append(180 * mean)
        coefficients.append(tuple(row))
    _, floors, errors = recipe.fields()
    shrinkage = []
    for region in (0, 1):
        maximum = isum(_max_linear(row[region]) for row in coefficients)
        if maximum.hi <= 0:
            shrinkage.append(I(1., 1.))
        else:
            available = floors[region] - errors[region]
            lower = max(0., min(1., (I(available.lo, available.lo) / (2 * maximum.hi)).lo))
            upper = 1. if maximum.lo <= 0 else min(1., (available / (2 * maximum)).hi)
            shrinkage.append(I(lower, max(lower, upper)))
    return tuple(coefficients), tuple(shrinkage)


def _mathematical_t_enclosure(cell, recipe, coefficients, shrinkage):
    raw = pair_residual_enclosure(cell, recipe)
    values = []
    for region in (0, 1):
        correction = shrinkage[region] * isum(row[region] * q for row, q in zip(coefficients, raw["Q"]))
        value = raw["floor"][region] + raw["Y_mathematical"][region] - correction

        structural = I(max(0., (raw["floor"][region] / 2 + raw["Y_mathematical"][region]).lo),
                       (2 * raw["floor"][region] + raw["Y_mathematical"][region]).hi)
        value = value.intersect(structural)
        if value is None or value.lo <= 0:
            raise ValueError("常数区间回放没有得到严格正 T")
        values.append(value)
    return tuple(values)


def _native_guard_bounds(recipe):
    _, floors, _ = recipe.fields()
    result = []
    for value in floors:
        upper = recipe.alpha_norm.exp() + 2 * value

        padding = up(128 * np.finfo(float).eps * max(1., upper.hi))
        result.append(I(max(np.nextafter(0., 1.), down((value / 2).lo - padding)),
                        up(upper.hi + padding)))
    return tuple(result)


def _t_enclosure(cell, recipe, coefficients, shrinkage):

    return _native_guard_bounds(recipe)


def _point_mean_roundoff(count, magnitude):


    operations = 16 * count + 32
    unit = I(2. ** -53, 2. ** -53)
    product = operations * unit
    if product.hi >= .5:
        raise ValueError("前缀过大，当前基本运算界不能认证原生均值舍入")
    gamma = product / (1 - product)
    return up((gamma * magnitude).hi + operations * np.nextafter(0., 1.))


def replay_positive_bank(partition: JointPairPartition, recipe: PositiveBankRecipe, *, prefixes: Sequence[int],
                         delta: float, optimization_cells: Sequence[int] | None = None,
                         certificate_cells: Sequence[int] | None = None):


    prefixes = tuple(prefixes)
    if (not prefixes or any(not isinstance(n, int) or isinstance(n, bool) or n < 2 for n in prefixes)
            or tuple(sorted(set(prefixes))) != prefixes or not 0 < delta < 1):
        raise ValueError("需要严格递增的至少两个独立pair前缀及有效错误率")
    if certificate_cells is not None and len(certificate_cells) < prefixes[-1]:
        raise ValueError("原始输入盒行数不足最后一个证书前缀")
    inner_integrals = _inner_control_integrals(partition, recipe)
    coefficients, shrinkage = _control_enclosure(partition, recipe, optimization_cells)
    cells = _selected_cells(partition, certificate_cells)
    values = [_t_enclosure(cell, recipe, coefficients, shrinkage) for cell in cells]
    mathematical_values = [_mathematical_t_enclosure(cell, recipe, coefficients, shrinkage) for cell in cells]
    _, floors, floor_error = recipe.fields()
    structural_lower = tuple(value / 2 for value in floors)
    structural_upper = tuple(recipe.alpha_norm.exp() + 2 * value for value in floors)
    logterm = (I(16., 16.) / delta).log()
    looks = []
    for index, count in enumerate(prefixes):
        means, lowers, uppers, variances, radii, mean_roundoff = [], [], [], [], [], []
        selected = values if certificate_cells is None else values[:count]
        for region in (0, 1):
            support = hull(row[region] for row in selected)
            real_mean = support if certificate_cells is None else isum(row[region] for row in selected) / count
            rounding = _point_mean_roundoff(count, max(abs(real_mean.lo), abs(real_mean.hi)))
            mean = real_mean + I(-rounding, rounding)

            spread = I(support.hi, support.hi) - support.lo
            variance = I(0., (I(count, count) / (count - 1) * spread.square() / 4).hi)
            width = structural_upper[region] - structural_lower[region]
            radius = (2 * variance * logterm / count).sqrt() + 7 * width * logterm / (3 * (count - 1))
            error = floor_error[region]
            endpoint_padding = up(128 * np.finfo(float).eps * max(1., structural_upper[region].hi))
            endpoint_range = I(max(0., down(structural_lower[region].lo - error - endpoint_padding)),
                               up(structural_upper[region].hi + error + endpoint_padding))
            lowers.append(endpoint_range)
            uppers.append(endpoint_range)
            means.append(mean)
            variances.append(variance)
            radii.append(radius)
            mean_roundoff.append(I(-rounding, rounding))
        looks.append({"index": index, "pair_count": count, "mean_bounds": means,
                      "ci_lower_bounds": lowers, "ci_upper_bounds": uppers,
                      "sample_variance_bounds": variances, "mathematical_eb_radius_bounds": radii,
                      "mathematical_floor_error_bounds": [I(0., value) for value in floor_error],
                      "point_mean_roundoff_bounds": mean_roundoff,
                      "possible_status": ["ok", "numerically_unresolved_outer_bound", "incompatible_certificate", "failed"],
                      "mathematical_ci_compatibility": "nonempty_at_sample_mean",
                      "arithmetic_scope": "native_guard_and_endpoint_outer_bounds",
                      "numerical_status": "native_failure_branches_retained",
                      "tight_native_ci_relation": "unresolved"})
    return {"status": "enclosed", "scope": "all_uniform_inputs" if optimization_cells is None and certificate_cells is None else "specified_input_boxes",
            "coverage": partition.coverage(), "controls": {"coefficients": coefficients, "shrinkage": shrinkage,
                "arithmetic_scope": "real_accumulation_formula_only", "native_fit_roundoff_verified": False},
            "cell_T_bounds": values, "mathematical_cell_T_bounds": mathematical_values,
            "structural_lower_bounds": structural_lower,
            "structural_upper_bounds": structural_upper, "inner_control_integral_bounds": inner_integrals, "looks": looks,
            "inference_eligible": False,
            "proof": "raw_joint_pairs_and_controls_retained; native_T_guard_and_CI_endpoint_ranges_enclosed",
            "unresolved_obligations": ["native_control_fit_roundoff", "tight_native_BM_EB_endpoint_relation",
                                        "native_discrete_uniform_boundary_mapping"]}
