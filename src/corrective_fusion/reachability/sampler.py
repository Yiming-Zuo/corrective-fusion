from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
import math
from typing import Iterable

import numpy as np
from mpmath.ctx_iv import MPIntervalContext
from scipy.special import ndtri

from ..mechanism.intervals import Interval as I, down, up


def _fraction(value):
    if isinstance(value, Fraction):
        return value
    if isinstance(value, (float, np.floating)):
        if not math.isfinite(value):
            raise ValueError("Uniform 盒端点必须有限")
        return Fraction.from_float(float(value))
    return Fraction(value)


def _float_bounds(value: Fraction):
    point = float(value)
    exact = Fraction.from_float(point)
    return (down(point) if exact > value else point,
            up(point) if exact < value else point)


def _fraction_interval(low: Fraction, high: Fraction):
    return I(_float_bounds(low)[0], _float_bounds(high)[1])


@dataclass(frozen=True)
class UniformBox:

    bounds: tuple[tuple[Fraction, Fraction], ...]

    def __post_init__(self):
        values = tuple((_fraction(a), _fraction(b)) for a, b in self.bounds)
        if not values or any(not 0 <= a < b <= 1 for a, b in values):
            raise ValueError("Uniform 盒须为 [0,1] 中的正体积有理盒")
        object.__setattr__(self, "bounds", values)

    @classmethod
    def unit(cls, dimension):
        if not isinstance(dimension, int) or isinstance(dimension, bool) or dimension < 1:
            raise ValueError("Uniform 维数须为正整数")
        return cls(tuple((Fraction(0), Fraction(1)) for _ in range(dimension)))

    @property
    def dimension(self):
        return len(self.bounds)

    @property
    def volume(self):
        return math.prod((b-a for a, b in self.bounds), start=Fraction(1))

    def reflected(self):
        return UniformBox(tuple((1-b, 1-a) for a, b in self.bounds))

    def to_dict(self):
        return {"bounds": [[str(a), str(b)] for a, b in self.bounds],
                "volume": str(self.volume),
                "boundary_scope": "cell_interior; partition_hyperplanes_have_zero_continuous_uniform_mass"}


def split_uniform_box(box: UniformBox, axis: int, cut):
    if not isinstance(axis, int) or isinstance(axis, bool) or not 0 <= axis < box.dimension:
        raise ValueError("分割轴不属于 Uniform 输入")
    cut = _fraction(cut)
    low, high = box.bounds[axis]
    if not low < cut < high:
        raise ValueError("分割点必须严格位于该轴内部")
    left, right = list(box.bounds), list(box.bounds)
    left[axis], right[axis] = (low, cut), (cut, high)
    children = UniformBox(tuple(left)), UniformBox(tuple(right))
    assert children[0].volume + children[1].volume == box.volume
    return children


def uniform_partition_from_tree(box: UniformBox, tree):

    if tree is None:
        return (box,)
    if not isinstance(tree, dict) or set(tree) != {"axis", "cut", "left", "right"}:
        raise ValueError("覆盖树节点必须仅含 axis/cut/left/right，叶为 null")
    left, right = split_uniform_box(box, tree["axis"], tree["cut"])
    return (uniform_partition_from_tree(left, tree["left"])
            + uniform_partition_from_tree(right, tree["right"]))


def validate_uniform_partition(boxes: Iterable[UniformBox], *, dimension=None):
    boxes = tuple(boxes)
    if not boxes:
        raise ValueError("Uniform 分区不能为空")
    dimension = boxes[0].dimension if dimension is None else dimension
    if any(box.dimension != dimension for box in boxes):
        raise ValueError("Uniform 分区维数不一致")
    for index, first in enumerate(boxes):
        for second in boxes[index+1:]:
            if all(max(a, c) < min(b, d)
                   for (a, b), (c, d) in zip(first.bounds, second.bounds)):
                raise ValueError("Uniform 分区含正质量重叠")
    if sum((box.volume for box in boxes), Fraction(0)) != 1:
        raise ValueError("Uniform 分区没有覆盖完整单位盒")
    return {"covered_mass": "1", "unprocessed_mass": "0", "cells": len(boxes),
            "arithmetic": "exact_rational_boxes", "boundary_mass": "0"}


@lru_cache(maxsize=4096)
def _normal_cdf_bounds(point: float):

    if point == -math.inf:
        return I(0., 0.)
    if point == math.inf:
        return I(1., 1.)
    if point == 0:
        return I(.5, .5)
    if point < 0:
        positive = _normal_cdf_bounds(-point)
        return I(max(0., down(1-positive.hi)), min(1., up(1-positive.lo)))
    iv = MPIntervalContext()
    iv.dps = 90
    x = iv.mpf(point)
    if point > 8:
        density = iv.exp(-x*x/2)/iv.sqrt(2*iv.pi)
        lower = 1-density/x
        upper = 1-density*x/(1+x*x)
        return I(max(0., down(float(lower.a))), min(1., up(float(upper.b))))
    term, total = x, x
    square = x*x
    for k in range(400):
        following = -term*square*(2*k+1)/(2*(k+1)*(2*k+3))
        magnitude = up(max(abs(float(following.a)), abs(float(following.b))))
        if k+1 > point*point/2 and magnitude < 1e-75:
            error = iv.mpf([0, magnitude])
            integral = total + iv.mpf([-float(error.b), float(error.b)])
            value = iv.mpf(.5)+integral/iv.sqrt(2*iv.pi)
            return I(max(0., down(float(value.a))), min(1., up(float(value.b))))
        total += following
        term = following
    raise ArithmeticError("正态分布区间积分未收敛")


@lru_cache(maxsize=2048)
def _normal_quantile_bounds(probability: Fraction):
    if probability == 0:
        return I(-math.inf, -math.inf)
    if probability == 1:
        return I(math.inf, math.inf)
    p_low, p_high = _float_bounds(probability)
    estimate = float(ndtri(float(probability)))
    if not math.isfinite(estimate) or abs(estimate) > 8:
        if probability < Fraction(1, 2):
            return I(-math.inf, 0.)
        return I(0., math.inf)
    gap = max(math.ulp(estimate), math.ulp(1.0))*8
    for _ in range(20):
        low, high = estimate-gap, estimate+gap
        if _normal_cdf_bounds(low).hi <= p_low and _normal_cdf_bounds(high).lo >= p_high:
            return I(low, high)
        gap *= 2

    low, high = -math.inf, math.inf
    for candidate in (-8., -6., -4., -3., -2., -1., 0., 1., 2., 3., 4., 6., 8.):
        cdf = _normal_cdf_bounds(candidate)
        if cdf.hi <= p_low:
            low = candidate
        if cdf.lo >= p_high and high == math.inf:
            high = candidate
    return I(low, high)


def _wrap_interval(value: I, bound: float):

    b = Fraction.from_float(float(bound))
    if not math.isfinite(value.lo) or not math.isfinite(value.hi) or value.width >= 2*bound:
        return I(-bound, bound)
    lo, hi = Fraction.from_float(value.lo), Fraction.from_float(value.hi)
    first, last = (lo+b)//(2*b), (hi+b)//(2*b)
    if first != last:
        return I(-bound, bound)
    low, high = _float_bounds(lo-first*2*b)[0], _float_bounds(hi-first*2*b)[1]
    return I(max(-bound, low), min(bound, high))


def _spline_support(value: I, bound: float):
    if value.hi < -bound or value.lo > bound:
        return value
    return I(min(value.lo, -bound), max(value.hi, bound))


def _linear_intervals(layer, values):

    import torch
    if type(layer) is not torch.nn.Linear:
        raise TypeError("transform_net 只允许原生 Linear 仿射层")
    weight = layer.weight.detach().cpu().numpy()
    bias = np.zeros(weight.shape[0]) if layer.bias is None else layer.bias.detach().cpu().numpy()
    if weight.shape[1] != len(values) or not np.isfinite(weight).all() or not np.isfinite(bias).all():
        raise ValueError("网络仿射层参数无效")
    lower = np.asarray([value.lo for value in values])
    upper = np.asarray([value.hi for value in values])
    finite = np.isfinite(lower) & np.isfinite(upper)
    affected = (weight[:, ~finite] != 0).any(axis=1)
    lower = np.where(finite, lower, 0.)
    upper = np.where(finite, upper, 0.)
    positive, negative = np.maximum(weight, 0.), np.minimum(weight, 0.)
    lo = positive @ lower + negative @ upper + bias
    hi = positive @ upper + negative @ lower + bias
    n = weight.shape[1]
    gamma = (2*n+8)*2.**-53/(1-(2*n+8)*2.**-53)
    magnitude = (np.abs(weight) @ np.maximum(np.abs(lower), np.abs(upper)) + np.abs(bias))/(1-gamma)
    error = np.nextafter(gamma*magnitude+(2*n+8)*np.nextafter(0., 1.), np.inf)
    return [I(-math.inf, math.inf) if affected[index] or not np.isfinite([a, b, e]).all()
            else I(down(a-e), up(b+e)) for index, (a, b, e) in enumerate(zip(lo, hi, error))]


def _periodic_features(preprocessing, values):
    import torch
    from normflows.utils.nn import PeriodicFeaturesElementwise
    if type(preprocessing) is not PeriodicFeaturesElementwise or type(preprocessing.activation) is not torch.nn.Identity:
        raise TypeError("transform_net 出现未认证的周期预处理")
    indices = preprocessing.ind.detach().cpu().numpy().tolist()
    complement = preprocessing.ind_.detach().cpu().numpy().tolist()
    inverse = preprocessing.inv_perm.detach().cpu().numpy().tolist()
    if sorted(indices+complement) != list(range(len(values))) or sorted(inverse) != list(range(len(values))):
        raise ValueError("周期预处理的坐标置换无效")
    if any(inverse[original] != position for position, original in enumerate(indices+complement)):
        raise ValueError("周期预处理的逆置换不匹配")
    scale = np.asarray(preprocessing.scale.detach().cpu() if hasattr(preprocessing.scale, "detach") else preprocessing.scale)
    scale = np.broadcast_to(scale, (len(indices),))
    weights = preprocessing.weights.detach().cpu().numpy()
    output = list(values)
    iv = MPIntervalContext()
    iv.dps = 60
    for position, index in enumerate(indices):
        angle = values[index]*float(scale[position])
        if not np.isfinite([angle.lo, angle.hi]).all():
            sine = cosine = I(-1., 1.)
        else:
            raw = iv.mpf([angle.lo, angle.hi])
            sin_raw, cos_raw = iv.sin(raw), iv.cos(raw)
            sine = I(down(float(sin_raw.a)), up(float(sin_raw.b)))
            cosine = I(down(float(cos_raw.a)), up(float(cos_raw.b)))
        value = float(weights[position, 0])*sine+float(weights[position, 1])*cosine
        if preprocessing.apply_bias:
            value += float(preprocessing.bias.detach().cpu().numpy()[position])
        output[index] = value
    return output


def _network_intervals(network, values):

    import torch
    from normflows.nets.resnet import ResidualNet, ResidualBlock
    if type(network) is not ResidualNet or network.context_features is not None:
        raise TypeError("仅支持当前原生无context ResidualNet")
    if network.preprocessing is not None:
        values = _periodic_features(network.preprocessing, values)
    values = _linear_intervals(network.initial_layer, values)
    for block in network.blocks:
        if (type(block) is not ResidualBlock or block.use_batch_norm
                or type(block.activation) is not torch.nn.ReLU
                or type(block.dropout) is not torch.nn.Dropout or block.dropout.p != 0):
            raise TypeError("ResidualBlock 的归一化、激活或随机层未获区间规则")
        relu = lambda x: [I(max(0., v.lo), max(0., v.hi)) for v in x]
        hidden = _linear_intervals(block.linear_layers[0], relu(values))
        hidden = _linear_intervals(block.linear_layers[1], relu(hidden))
        values = [a+b for a, b in zip(values, hidden)]
    return _linear_intervals(network.final_layer, values)


def _softmax_intervals(logits):
    if not all(np.isfinite([x.lo, x.hi]).all() for x in logits):
        return None
    shift = max(x.hi for x in logits)
    terms = [(value-shift).exp() for value in logits]
    terms = [I(max(0., x.lo), max(0., x.hi)) for x in terms]
    from ..mechanism.intervals import isum
    total = isum(terms)
    if total.lo <= 0:
        return None
    return [(term/total).intersect(I(0., 1.)) for term in terms]


def _softplus(value):

    if value.lo > 20:
        return value
    iv = MPIntervalContext()
    iv.dps = 60
    def endpoint(x):
        raw = iv.mpf(x)
        return raw+iv.log(1+iv.exp(-raw)) if x >= 0 else iv.log(1+iv.exp(raw))
    lower, upper = endpoint(value.lo), endpoint(min(value.hi, 20.))
    low, high = max(0., down(float(lower.a))), up(float(upper.b))
    if value.hi > 20:
        low, high = min(low, 20.), max(high, value.hi)
    return I(low, high)


def _spline_parameters(width_logits, height_logits, derivative_logits, *, bound,
                       min_width, min_height, min_derivative, tail):
    from ..mechanism.intervals import isum
    widths, heights = _softmax_intervals(width_logits), _softmax_intervals(height_logits)
    if widths is None or heights is None or not all(np.isfinite([x.lo, x.hi]).all() for x in derivative_logits):
        return None
    n = len(widths)
    widths = [2*bound*(min_width+(1-n*min_width)*value) for value in widths]
    heights = [2*bound*(min_height+(1-n*min_height)*value) for value in heights]

    x = [I(-bound, -bound)] + [-bound+isum(widths[:j]) for j in range(1, n)] + [I(bound, bound)]
    y = [I(-bound, -bound)] + [-bound+isum(heights[:j]) for j in range(1, n)] + [I(bound, bound)]

    widths = [x[j+1]-x[j] for j in range(n)]
    heights = [y[j+1]-y[j] for j in range(n)]
    raw = list(derivative_logits)
    constant = float(np.log(np.exp(1-min_derivative)-1))
    if len(raw) == n-1 and tail == "linear":
        raw = [I(constant, constant), *raw, I(constant, constant)]
    elif len(raw) == n and tail == "circular":
        raw = [*raw, raw[0]]
    elif len(raw) == n+1:
        if tail == "linear":
            raw[0] = raw[-1] = I(constant, constant)
        elif tail == "circular":
            raw[-1] = raw[0]
        else:
            raise ValueError("未知RQS尾类型")
    else:
        raise ValueError("RQS导数维数与tail约定不符")
    derivatives = [min_derivative+_softplus(value) for value in raw]
    return x, y, widths, heights, derivatives


def _rqs_forward_theta(theta, knot, height, delta, first, last):
    square = theta.square()
    product = theta*(1-theta)
    product = product.intersect(I(0., .25))
    denominator = delta+(first+last-2*delta)*product

    denominator = denominator.intersect(I(max(0., down(delta.lo/2)), math.inf))
    if denominator is None or denominator.lo <= 0:
        return None
    return knot+height*(delta*square+first*product)/denominator


def _inverse_theta(value, knot, height, delta, first, last):
    y = value-knot
    change = first+last-2*delta
    a = y*change+height*(delta-first)
    b = height*first-y*change
    c = -delta*y
    discriminant = b.square()-4*a*c
    if discriminant.hi >= 0:
        root_denominator = -b-I(max(0., discriminant.lo), discriminant.hi).sqrt()
        if root_denominator.hi < 0:
            root = (2*c/root_denominator).intersect(I(0., 1.))
            if root is not None:
                return root

    lower, upper = 0., 1.
    left, right = 0., 1.
    for _ in range(24):
        middle = (left+right)/2
        mapped = _rqs_forward_theta(I(middle, middle), knot, height, delta, first, last)
        if mapped is not None and mapped.hi < value.lo:
            lower = middle
            left = middle
        else:
            right = middle
    left, right = 0., 1.
    for _ in range(24):
        middle = (left+right)/2
        mapped = _rqs_forward_theta(I(middle, middle), knot, height, delta, first, last)
        if mapped is not None and mapped.lo > value.hi:
            upper = middle
            right = middle
        else:
            left = middle
    return I(lower, upper)


def _rqs_interval(value, parameters, *, bound, inverse):

    from ..mechanism.intervals import hull
    if parameters is None:
        return _spline_support(value, bound), False
    x, y, widths, heights, derivative = parameters
    rows = []
    if value.lo < -bound:
        rows.append(I(value.lo, min(value.hi, -bound)))
    if value.hi > bound:
        rows.append(I(max(value.lo, bound), value.hi))
    interior = value.intersect(I(-bound, bound))
    if interior is not None:
        knots = y if inverse else x
        for index, (width, height) in enumerate(zip(widths, heights)):
            selected = interior.intersect(I(knots[index].lo, knots[index+1].hi))
            if selected is None:
                continue
            delta = height/width
            if width.lo <= 0 or height.lo <= 0 or delta.lo <= 0:
                return _spline_support(value, bound), False
            if inverse:
                theta = _inverse_theta(selected, y[index], height, delta, derivative[index], derivative[index+1])
                mapped = x[index]+theta*width
                limited = mapped.intersect(I(x[index].lo, x[index+1].hi))
            else:
                theta = ((selected-x[index])/width).intersect(I(0., 1.))
                mapped = None if theta is None else _rqs_forward_theta(theta, y[index], height, delta,
                    derivative[index], derivative[index+1])
                limited = None if mapped is None else mapped.intersect(I(y[index].lo, y[index+1].hi))
            if limited is None:
                return _spline_support(value, bound), False
            rows.append(limited.intersect(I(-bound, bound)))
    if not rows or any(row is None for row in rows):
        return _spline_support(value, bound), False
    return hull(rows), True


def _native_spline_intervals(layer, values, bound):

    coupling = layer.spline.prqct
    identity = coupling.identity_features.detach().cpu().numpy().tolist()
    transformed = coupling.transform_features.detach().cpu().numpy().tolist()
    result = list(values)
    precise, fallback = 0, 0
    unconditional = coupling.unconditional_transform
    if unconditional is not None:
        weights = unconditional.unnormalized_widths.detach().cpu().numpy()
        heights = unconditional.unnormalized_heights.detach().cpu().numpy()
        derivatives = unconditional.unnormalized_derivatives.detach().cpu().numpy()
        tails = unconditional.tails if isinstance(unconditional.tails, (tuple, list)) else [unconditional.tails]*len(identity)
        for position, index in enumerate(identity):
            parameters = _spline_parameters([I(v, v) for v in weights[position]], [I(v, v) for v in heights[position]],
                [I(v, v) for v in derivatives[position]], bound=bound, min_width=unconditional.min_bin_width,
                min_height=unconditional.min_bin_height, min_derivative=unconditional.min_derivative, tail=tails[position])
            result[index], ok = _rqs_interval(values[index], parameters, bound=bound, inverse=True)
            precise += ok
            fallback += not ok
    params = _network_intervals(coupling.transform_net, [result[index] for index in identity])
    multiplier = coupling._transform_dim_multiplier()
    if len(params) != len(transformed)*multiplier:
        raise ValueError("transform_net 输出维数与RQS参数不符")
    tails = coupling.tails if isinstance(coupling.tails, (tuple, list)) else [coupling.tails]*len(transformed)
    scale = float(np.sqrt(coupling.transform_net.hidden_features))
    for position, index in enumerate(transformed):
        row = params[position*multiplier:(position+1)*multiplier]
        n = coupling.num_bins
        parameters = _spline_parameters([value/scale for value in row[:n]],
            [value/scale for value in row[n:2*n]], row[2*n:], bound=bound,
            min_width=coupling.min_bin_width, min_height=coupling.min_bin_height,
            min_derivative=coupling.min_derivative, tail=tails[position])
        result[index], ok = _rqs_interval(values[index], parameters, bound=bound, inverse=True)
        precise += ok
        fallback += not ok
    return result, precise, fallback


def _sigmoid_bounds(value: I):
    if value.lo == -math.inf:
        low = 0.
    else:
        low = (1/(1+(-I(value.lo, value.lo)).exp())).lo
    if value.hi == math.inf:
        high = 1.
    else:
        high = (1/(1+(-I(value.hi, value.hi)).exp())).hi
    return I(max(0., low), min(1., high))


def _check_native(base):
    from ..sampling.flow import BoxSplineFlow
    from ..sampling.rejection import FrozenBase
    if type(base) is not FrozenBase or type(base.flow) is not BoxSplineFlow:
        raise TypeError("只能验证原生 FrozenBase / BoxSplineFlow；未知 transport 不能借用其证明")
    flow = base.flow
    if (not np.array_equal(base.lower, base.domain.lower) or not np.array_equal(base.upper, base.domain.upper)
            or not np.array_equal(base.periodic, base.domain.periodic)
            or not np.array_equal(base.lower, flow.lower.detach().cpu().numpy())
            or not np.array_equal(base.upper, flow.upper.detach().cpu().numpy())
            or not np.array_equal(base.periodic, flow.periodic.detach().cpu().numpy())):
        raise ValueError("冻结 transport 与当前物理域边界不一致")
    if base.log_volume != float(np.log(base.upper-base.lower).sum()):
        raise ValueError("预提议宽分量的体积约定已改变")
    if not all(np.isfinite(value.detach().cpu().numpy()).all() for value in flow.state_dict().values()):
        raise ValueError("native flow 含非有限参数，不能认证其映射")


def _flow_coordinates(base, box: UniformBox):
    from ..sampling.flow import _LinearTailSafeSpline
    from normflows.flows import PeriodicShift
    flow, bound = base.flow, float(base.flow.config.tail_bound)
    if not math.isfinite(bound) or bound <= 0:
        raise ValueError("native RQS 必须有有限正的 tail_bound")
    latent = []
    for periodic, (lo, hi) in zip(base.periodic, box.bounds[1:]):
        if periodic:
            latent.append((2*_fraction_interval(lo, hi)-1)*bound)
        else:
            lower, upper = _normal_quantile_bounds(lo), _normal_quantile_bounds(hi)
            latent.append(I(lower.lo, upper.hi))
    support_enlargements, parameterized_coordinates, support_fallbacks = 0, 0, 0
    for layer in flow.layers:
        if type(layer) is _LinearTailSafeSpline:
            coupling = layer.spline.prqct
            if float(layer.bound) != bound or float(coupling.tail_bound) != bound or not (
                    coupling.min_bin_width > 0 and coupling.min_bin_height > 0 and coupling.min_derivative > 0):
                raise ValueError("RQS 边界或单调性参数与 native 支撑证明不符")
            if (coupling.num_bins < 2 or coupling.min_bin_width*coupling.num_bins >= 1
                    or coupling.min_bin_height*coupling.num_bins >= 1):
                raise ValueError("RQS 最小 bin 约束不能保证正宽度")
            tails = coupling.tails if isinstance(coupling.tails, (list, tuple)) else (coupling.tails,)
            if not all(tail in ("linear", "circular") for tail in tails):
                raise ValueError("RQS 使用了不在 native 证明内的 tail 类型")
            unconditional = coupling.unconditional_transform
            if unconditional is not None and (float(unconditional.tail_bound) != bound or not (
                    unconditional.min_bin_width > 0 and unconditional.min_bin_height > 0
                    and unconditional.min_derivative > 0)):
                raise ValueError("无条件 RQS 与 native 支撑证明不符")
            if unconditional is not None:
                bins = unconditional.unnormalized_widths.shape[-1]
                if (bins < 2 or unconditional.unnormalized_heights.shape[-1] != bins
                        or unconditional.min_bin_width*bins >= 1 or unconditional.min_bin_height*bins >= 1):
                    raise ValueError("无条件 RQS 的 bin 约束不能保证正宽度")
            identity = coupling.identity_features.detach().cpu().numpy().tolist()
            transformed = coupling.transform_features.detach().cpu().numpy().tolist()
            if sorted(identity+transformed) != list(range(base.dimension)):
                raise ValueError("RQS 掩码不覆盖全部坐标")
            previous = latent
            latent, precise, fallback = _native_spline_intervals(layer, latent, bound)
            parameterized_coordinates += precise
            support_fallbacks += fallback
            support_enlargements += sum(new.width > old.width for new, old in zip(latent, previous))
        elif type(layer) is PeriodicShift:
            raw_bound = np.asarray(layer.bound.detach().cpu() if hasattr(layer.bound, "detach") else layer.bound)
            raw_shift = np.asarray(layer.shift.detach().cpu() if hasattr(layer.shift, "detach") else layer.shift)
            limits = np.broadcast_to(raw_bound, (len(layer.ind),))
            shifts = np.broadcast_to(raw_shift, (len(layer.ind),))
            if (len(set(map(int, layer.ind))) != len(layer.ind)
                    or any(not 0 <= int(index) < base.dimension or not base.periodic[int(index)] for index in layer.ind)
                    or not np.all(limits == bound)):
                raise ValueError("PeriodicShift 改变了非周期坐标或其圆周范围")
            for index, shift in zip(layer.ind, shifts):
                latent[int(index)] = _wrap_interval(latent[int(index)]+float(shift), bound)
        else:
            raise TypeError("flow 层类型不支持当前区间运算")
    output = []
    for index, value in enumerate(latent):
        if base.periodic[index]:
            value = _wrap_interval(value, bound)
            fraction = (value/bound+1)/2
        else:
            fraction = _sigmoid_bounds(value)
        mapped = (I(float(base.lower[index]), float(base.lower[index]))
                  + (I(float(base.upper[index]), float(base.upper[index]))-float(base.lower[index]))*fraction)

        output.append(mapped.intersect(I(float(base.lower[index]), float(base.upper[index]))))
    return output, {"map_rule": "native_residual_net_and_piecewise_rqs_intervals",
                    "source": "normflows==1.7.3: nets/resnet.py; utils/nn.py; utils/splines.py",
                    "parameterized_rqs_coordinates": parameterized_coordinates,
                    "support_fallback_coordinates": support_fallbacks,
                    "support_enlargements": support_enlargements,
                    "bounds_not_decisive": support_fallbacks > 0}


def _wide_coordinates(base, box):
    values = []
    for lower, upper, (a, b) in zip(base.lower, base.upper, box.bounds[1:]):
        mapped = (I(float(lower), float(lower))
                  + (I(float(upper), float(upper))-float(lower))*_fraction_interval(a, b))
        values.append(mapped.intersect(I(float(lower), float(upper))))
    return values, {"map_rule": "native_wide_affine", "bounds_not_decisive": False}


def _regions(domain, values):
    from ..backends.coordinates import MolecularDomain, _interval_box_is_inside
    from ..examples import AnalyticDomain
    bounds = np.asarray([value.to_list() for value in values])
    if type(domain) is MolecularDomain:
        for region in (0, 1):
            if _interval_box_is_inside(domain, bounds, region):
                return frozenset((region,)), "molecular_interval_geometry"
        return frozenset((-1, 0, 1)), "molecular_geometry_not_decisive"
    if type(domain) is AnalyticDomain:
        if np.any(bounds[:, 0] < domain.lower) or np.any(bounds[:, 1] > domain.upper):
            return frozenset((-1, 0, 1)), "analytic_support_boundary_not_decisive"
        lo, hi = bounds[5]
        half_pi = np.pi/2
        if -half_pi < lo and hi < half_pi:
            return frozenset((0,)), "native_analytic_torsion_interval"
        if hi < -half_pi or lo > half_pi:
            return frozenset((1,)), "native_analytic_torsion_interval"
        return frozenset((0, 1)), "native_analytic_legal_box_crosses_region_boundary"
    return frozenset((-1, 0, 1)), "unsupported_domain_interval_rule"


def classify_physical_box(domain, bounds):

    array = np.asarray(bounds, float)
    if array.shape != (domain.dimension, 2) or not np.isfinite(array).all() or np.any(array[:, 0] > array[:, 1]):
        raise ValueError("物理盒边界必须是形状正确的有限有序区间")
    regions, rule = _regions(domain, [I(*row) for row in array])
    from ..examples import AnalyticDomain
    from ..backends.coordinates import MolecularDomain
    scope = ("controlled_engineering_fixture" if type(domain) is AnalyticDomain else
             "molecular_domain" if type(domain) is MolecularDomain else "unsupported_domain")
    return {"possible_regions": sorted(regions), "rule": rule,
            "scope": scope,
            "defined_point_geometry_only": True}


@dataclass(frozen=True)
class PairCellEnclosure:
    box: UniformBox
    physical_bounds: np.ndarray
    regions: tuple[frozenset[int], frozenset[int]]
    log_pre_bounds: tuple[I, I]
    branches: tuple[str, str]
    proof: dict

    def to_dict(self):
        return {"uniform_box": self.box.to_dict(), "physical_bounds": self.physical_bounds.tolist(),
                "possible_regions": [sorted(value) for value in self.regions],
                "log_pre_bounds": [value.to_list() for value in self.log_pre_bounds],
                "branches": list(self.branches), "proof": self.proof}


@dataclass(frozen=True)
class PairEnclosure:
    input_box: UniformBox
    cells: tuple[PairCellEnclosure, ...]
    binding: dict

    @property
    def volume(self):
        return self.input_box.volume

    def to_dict(self):
        return {"schema": "corrective_fusion.antithetic-map-enclosure.v1", "uniform_box": self.input_box.to_dict(),
                "cells": [cell.to_dict() for cell in self.cells], "input_binding": self.binding,
                "scope": self.binding["domain_scope"],
                "pair_dependence": "same_U_box_and_exact_reflection",
                "floating_program_totality": "not_certified_by_map_enclosure"}


def enclose_antithetic_pair(base, uniform_box):

    _check_native(base)
    box = uniform_box if isinstance(uniform_box, UniformBox) else UniformBox(tuple(uniform_box))
    if box.dimension != base.uniform_dimension:
        raise ValueError("Uniform 盒维数不匹配 D+1 transport 输入")
    weight = Fraction.from_float(base.wide_weight)
    pending = [box]
    for cut in sorted({weight, 1-weight}):
        divided = []
        for item in pending:
            if item.bounds[0][0] < cut < item.bounds[0][1]:
                divided.extend(split_uniform_box(item, 0, cut))
            else:
                divided.append(item)
        pending = divided
    cells = []
    volume = math.prod((Fraction.from_float(float(b))-Fraction.from_float(float(a))
                        for a, b in zip(base.lower, base.upper)), start=Fraction(1))
    lower_density = _fraction_interval(weight, weight)/_fraction_interval(volume, volume)
    log_lower = min(lower_density.log().lo, down(math.log(base.wide_weight)-base.log_volume))
    for item in pending:
        physical, labels, branches, rules, densities = [], [], [], [], []
        for argument in (item, item.reflected()):
            middle = sum(argument.bounds[0])/2
            branch = "wide" if middle < weight else "flow"
            values, rule = (_wide_coordinates(base, argument) if branch == "wide"
                            else _flow_coordinates(base, argument))
            regions, geometry_rule = _regions(base.domain, values)
            physical.append([value.to_list() for value in values])
            labels.append(regions)
            branches.append(branch)
            rules.append({**rule, "region_rule": geometry_rule})
            densities.append(I(log_lower, math.inf))
        cells.append(PairCellEnclosure(item, np.asarray(physical), tuple(labels), tuple(densities),
            tuple(branches), {"transport_rules": rules,
                            "region_labels_supplied_by_caller": False,
                            "mixture_boundary_mass": "0_under_continuous_uniform",
                            "arithmetic": "outward_intervals_of_real_native_map; exact_rational_uniform_partition",
                            "floating_failures": "require_separate_full_program_analysis"}))
    assert sum((cell.box.volume for cell in cells), Fraction(0)) == box.volume
    from ..backends.coordinates import MolecularDomain
    from ..examples import AnalyticDomain
    domain_scope = ("controlled_engineering_fixture" if type(base.domain) is AnalyticDomain else
                    "molecular_domain" if type(base.domain) is MolecularDomain else "unsupported_domain")
    return PairEnclosure(box, tuple(cells), {"flow_artifact": base.flow.artifact_identity(), "domain_scope": domain_scope,
        "domain": getattr(base.domain, "record", None), "lower": base.lower.tolist(),
        "upper": base.upper.tolist(), "periodic": base.periodic.tolist(),
        "wide_weight": base.wide_weight})
