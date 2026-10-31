from dataclasses import dataclass
from threading import RLock
import math
import numpy as np
from scipy.special import logsumexp
import mpmath as mp

_IV_LOCK = RLock()
GAMMAS = 2.0 ** (-np.arange(1, 17))


@dataclass(frozen=True)
class Interval:
    low: float
    high: float
    status: str = "ok"

    def __post_init__(self):
        if np.isnan(self.low) or np.isnan(self.high) or self.low > self.high:
            raise ValueError("区间端点非法")

    def to_dict(self):
        return {"low": self.low, "high": self.high, "status": self.status}

    @property
    def width(self):
        return self.high-self.low


def _iv_float(value, upward):

    return float(np.nextafter(float(value.b if upward else value.a), np.inf if upward else -np.inf))


def _capital_float(x, a, b, mu, positive):
    if not positive:
        return _capital_float(-x, -b, -a, -mu, True)
    denominator = mu-a
    numerator = x-a
    if np.any(denominator == 0):
        if np.any((denominator == 0) & (numerator > 0)):
            return np.inf
    ratio = np.divide(numerator, denominator, out=np.zeros_like(x), where=denominator != 0)
    logs = np.asarray([np.log1p(gamma*(ratio-1)).sum() for gamma in GAMMAS])
    return float(logsumexp(logs)-np.log(16.0))


def _capital_compare(x, a, b, mu, positive, threshold):

    if not positive:
        return _capital_compare(-x, -b, -a, -mu, True, threshold)
    denominator = mu-a
    if np.any(denominator == 0):
        if np.any((denominator == 0) & (x-a > 0)):
            return 1
    with _IV_LOCK:
        previous = mp.iv.prec
        try:
            for bits in (128, 256, 512):
                mp.iv.prec = bits
                candidate = mp.iv.mpf(float(mu))
                capital = mp.iv.mpf(0)

                for j in range(16):
                    gamma = mp.iv.mpf(2) ** (-j-1)
                    total = mp.iv.mpf(0)
                    for xi, ai in zip(x, a):
                        numerator = mp.iv.mpf(float(xi))-mp.iv.mpf(float(ai))
                        denom = candidate-mp.iv.mpf(float(ai))
                        ratio = mp.iv.mpf(0) if float(mu) == float(ai) else numerator/denom
                        total += mp.iv.log(1-gamma+gamma*ratio)
                    capital += mp.iv.exp(total)/16
                boundary = mp.iv.mpf(float(threshold))
                if capital.a > boundary.b:
                    return 1
                if capital.b < boundary.a:
                    return -1
            return 0
        finally:
            mp.iv.prec = previous


def bounded_mean_interval(values, lower, upper, delta=0.05, *, sides="two"):

    x = np.asarray(values, dtype=float).reshape(-1)
    a, b = np.broadcast_to(np.asarray(lower, dtype=float), x.shape), np.broadcast_to(np.asarray(upper, dtype=float), x.shape)
    if not len(x) or not 0 < delta < 1 or sides not in ("two", "lower", "upper"):
        raise ValueError("均值界输入为空、错误率或方向非法")
    if not np.isfinite(x).all() or not np.isfinite(a).all() or not np.isfinite(b).all() or np.any(a > b):
        raise ValueError("BM 需要有限观测与有依据的有限范围")
    if np.any(x < a) or np.any(x > b):
        raise ValueError("观测超出范围证书；不能裁剪或扩大为样本极差")
    if np.all(a == b):
        if not np.all(x == x[0]):
            raise ValueError("退化的逐行范围不支持共同条件均值")
        return Interval(float(x[0]), float(x[0]))
    if np.any(a == b):
        raise ValueError("混合退化范围必须先显式处理确定性观测")
    left, right = float(np.max(a)), float(np.min(b))
    if left >= right:
        raise ValueError("逐行范围没有共同均值的内部")
    threshold = (2 if sides == "two" else 1)/delta
    log_threshold = math.log(threshold)
    result = [left, right]
    status = "ok"
    for endpoint, positive in ((0, True), (1, False)):
        if (endpoint == 0 and sides == "upper") or (endpoint == 1 and sides == "lower"):
            continue
        outside = left if positive else right
        if _capital_float(x, a, b, outside, positive) < log_threshold:
            result[endpoint] = outside
            continue
        lo, hi = left, right
        for _ in range(60):
            mid = lo+(hi-lo)/2
            value = _capital_float(x, a, b, mid, positive)
            if (value >= log_threshold) == positive:
                lo = mid
            else:
                hi = mid
            if hi-lo <= (right-left)*2**-52:
                break
        candidate = lo if positive else hi
        distance = candidate-left if positive else right-candidate
        logarithmic_tail = False
        if np.all(a == a[0]) and np.all(b == b[0]) and distance < (right-left)*1e-8:
            normalized = (x-left)/(right-left) if positive else (right-x)/(right-left)
            nonzero = normalized[normalized > 0]
            if len(nonzero):

                count = len(nonzero)
                log_tail = float(np.mean(np.log(nonzero))-2*(np.log(16*threshold)+(len(x)-count)*np.log(2))/count)
                log_lo, log_hi = log_tail, 0.0
                for _ in range(60):
                    log_mid = (log_lo+log_hi)/2
                    tail = np.exp(log_mid)
                    proposed = left+(right-left)*tail if positive else right-(right-left)*tail
                    if _capital_float(x, a, b, proposed, positive) >= log_threshold:
                        log_lo = log_mid
                    else:
                        log_hi = log_mid
                    if log_hi-log_lo <= 2**-52*max(1, abs(log_mid)):
                        break
                tail = np.exp(log_lo)
                candidate = left+(right-left)*tail if positive else right-(right-left)*tail
                logarithmic_tail = True

        if logarithmic_tail:
            distance = candidate-left if positive else right-candidate
            displacement = max(distance*2**-50, float(np.nextafter(0.0, 1.0)))
        else:
            displacement = max((right-left)*2**-52, abs(candidate)*2**-52, np.finfo(float).tiny)
        for _ in range(32):
            candidate = max(left, candidate-displacement) if positive else min(right, candidate+displacement)
            comparison = _capital_compare(x, a, b, candidate, positive, threshold)
            if comparison == 1:
                break
            if candidate == outside:
                status = "numerically_unresolved_outer_bound"
                break
            displacement *= 2
        else:
            candidate = outside
            status = "numerically_unresolved_outer_bound"
        result[endpoint] = candidate
    if result[0] > result[1]:
        return Interval(left, right, "empty_betting_set")
    return Interval(max(left, float(np.nextafter(result[0], -np.inf))),
                    min(right, float(np.nextafter(result[1], np.inf))), status)


def empirical_bernstein_interval(values, lower, upper, delta=0.05):
    x = np.asarray(values, dtype=float).reshape(-1)
    if len(x) < 2 or not 0 < delta < 1 or not np.isfinite(x).all() or not np.isfinite([lower, upper]).all():
        raise ValueError("EB 需要至少两个有限观测及有限范围")
    if np.any(x < lower) or np.any(x > upper) or lower > upper:
        raise ValueError("EB 观测超出范围证书")
    with _IV_LOCK:
        previous = mp.iv.prec
        try:
            mp.iv.prec = 128
            v = [mp.iv.mpf(float(z)) for z in x]
            mean = sum(v)/len(v)
            variance = sum((z-mean)**2 for z in v)/(len(v)-1)
            logterm = mp.iv.log(4/mp.iv.mpf(float(delta)))
            radius = mp.iv.sqrt(2*variance*logterm/len(v))+7*(mp.iv.mpf(upper)-mp.iv.mpf(lower))*logterm/(3*(len(v)-1))
            return Interval(max(lower, _iv_float(mean-radius, False)), min(upper, _iv_float(mean+radius, True)))
        finally:
            mp.iv.prec = previous


def constant_interval(values, lower, upper, delta=0.005):
    eb = empirical_bernstein_interval(values, lower, upper, delta/2)
    bm = bounded_mean_interval(values, lower, upper, delta/2)
    low, high = max(eb.low, bm.low), min(eb.high, bm.high)
    if low > high:
        return Interval(eb.low, eb.high, "incompatible_certificate")
    return Interval(low, high, bm.status)


def general_region_interval(mean_weight, n, oscillation, delta=0.0225):

    if mean_weight <= 0 or n < 1 or oscillation < 0 or not np.isfinite([mean_weight, oscillation]).all():
        raise ValueError("区域均值、样本数或 log-weight oscillation 非法")
    if oscillation == 0:
        return Interval(mean_weight, mean_weight), 0.0
    if oscillation > 350:
        return Interval(0.0, np.inf, "range_too_wide"), np.inf
    kappa, b, epsilon = oscillation_parameters(oscillation, n, delta)
    if epsilon >= 1:
        return Interval(0.0, np.inf, "range_too_wide"), float(epsilon)
    return Interval(float(np.nextafter(mean_weight/(1+epsilon), -np.inf)),
                    float(np.nextafter(mean_weight/(1-epsilon), np.inf))), float(epsilon)


def oscillation_parameters(oscillation, n, delta):

    with _IV_LOCK:
        previous = mp.iv.prec
        try:
            mp.iv.prec = 128
            omega = mp.iv.mpf(float(oscillation))
            kappa = _iv_float(((mp.iv.exp(omega/2)-mp.iv.exp(-omega/2))/2)**2, True)
            b = _iv_float(mp.iv.exp(omega)-1, True)
            lam = mp.iv.log(4/mp.iv.mpf(float(delta)))
            linear = mp.iv.mpf(b)*lam/(3*n)
            epsilon = _iv_float(linear+mp.iv.sqrt(linear*linear+2*mp.iv.mpf(kappa)*lam/n), True)
            return kappa, b, epsilon
        finally:
            mp.iv.prec = previous
