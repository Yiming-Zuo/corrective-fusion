from dataclasses import dataclass
import numpy as np
import mpmath as mp
from scipy.special import logsumexp, exp1
from scipy.integrate import quad

from .statistics import Interval, bounded_mean_interval, _IV_LOCK, _iv_float
from .estimation import RT


def fit_control_coefficients(pilot_g, pilot_h):
    g, h = np.asarray(pilot_g, dtype=float), np.asarray(pilot_h, dtype=float)
    if g.shape != h.shape or g.ndim != 2 or len(g) < 2 or len(g) > 256 or not np.isfinite(g).all() or not np.isfinite(h).all():
        raise ValueError("参考控制系数只接受2至256个独立先导点")
    centered_g, centered_h = g-g.mean(axis=0), h-h.mean(axis=0)
    variance = np.mean(centered_h*centered_h, axis=0)
    covariance = np.mean(centered_g*centered_h, axis=0)
    active = variance >= 1e-12*np.maximum(1, np.mean(h*h, axis=0))
    b = np.zeros(g.shape[1])
    np.divide(covariance, variance, out=b, where=active)
    return b


def nested_control_estimate(g, h, b):

    g, h, b = np.asarray(g, dtype=float), np.asarray(h, dtype=float), np.asarray(b, dtype=float)
    if g.ndim != 2 or h.ndim != 2 or g.shape[1] != h.shape[1] or b.shape != (g.shape[1],) or len(h) < len(g):
        raise ValueError("嵌套两保真形状错误")
    if not np.isfinite(g).all() or not np.isfinite(h).all() or not np.isfinite(b).all():
        raise ValueError("参考计算失败不可删除或填零")
    n, M = len(g), len(h)
    estimate = g.mean(axis=0)+b*(h.mean(axis=0)-h[:n].mean(axis=0))
    coefficient = b*(1-n/M)
    first = g-coefficient*h[:n]
    variance = np.var(first, axis=0, ddof=1)/n
    if M > n:
        variance += coefficient*coefficient*np.var(h[n:], axis=0, ddof=1)/(M-n)
    return {"estimate": estimate, "variance_estimate": variance, "n_hf": n, "n_cheap": M,
            "conditional_unbiased_at_fixed_sample_sizes": True}


def certify_reference(g, h, b, g_ranges, h_ranges, *, total_components, delta=1/360):

    result = nested_control_estimate(g, h, b)
    g, h, b = np.asarray(g), np.asarray(h), np.asarray(b)
    if h_ranges is None and np.all(np.asarray(b) == 0):
        h_ranges = np.zeros((len(b), 2))
    if g_ranges is None or h_ranges is None:
        result.update(intervals=[Interval(-np.inf, np.inf, "missing_integrand_range") for _ in b], status="missing_integrand_range")
        return result
    gr, hr = np.asarray(g_ranges), np.asarray(h_ranges)
    if gr.shape != (len(b), 2) or hr.shape != (len(b), 2) or total_components < len(b):
        raise ValueError("参考标量组件数或范围不匹配")
    n, M = len(g), len(h)
    intervals, statuses = [], []
    for j, bj in enumerate(b):
        allocation = delta/(3*total_components)
        direct = bounded_mean_interval(g[:, j], gr[j, 0], gr[j, 1], allocation)
        if M == n or bj == 0:
            combined = direct
        else:
            c = bj*(1-n/M)
            first_low = gr[j, 0]+min(-c*hr[j, 0], -c*hr[j, 1])
            first_high = gr[j, 1]+max(-c*hr[j, 0], -c*hr[j, 1])
            first = bounded_mean_interval(g[:, j]-c*h[:n, j], np.nextafter(first_low, -np.inf), np.nextafter(first_high, np.inf), allocation)
            second_low, second_high = sorted((c*hr[j, 0], c*hr[j, 1]))
            second = bounded_mean_interval(c*h[n:, j], np.nextafter(second_low, -np.inf), np.nextafter(second_high, np.inf), allocation)
            low, high = max(direct.low, first.low+second.low), min(direct.high, first.high+second.high)
            if low > high:
                combined = Interval(direct.low, direct.high, "incompatible_reference_set")
            else:
                combined = Interval(np.nextafter(low, -np.inf), np.nextafter(high, np.inf))
        intervals.append(combined)
        statuses.append(combined.status)
    result.update(intervals=intervals, status="ok" if all(x == "ok" for x in statuses) else "unresolved")
    return result


def reference_integrands(log_f, log_reference_density, region, candidate_log_regional_densities):
    log_f, log_r, region = np.asarray(log_f), np.asarray(log_reference_density), np.asarray(region)
    if log_f.shape != log_r.shape or not np.isfinite(log_f).all() or not np.isfinite(log_r).all():
        raise ValueError("参考 HF 或真实混合密度失败")
    if not np.isin(region, (0, 1)).all():
        raise ValueError("参考样本必须来自合法域")
    columns, labels = [], []
    for R in (0, 1):
        column = np.zeros(len(region))
        column[region == R] = np.exp(log_f[region == R]-log_r[region == R])
        columns.append(column)
        labels.append(f"I/{R}")
    for name, log_q in candidate_log_regional_densities.items():
        log_q = np.asarray(log_q)
        if log_q.shape != (len(region), 2):
            raise ValueError("候选区域 log-density 应为 n×2")
        for R in (0, 1):
            rows = region == R
            if not np.isfinite(log_q[rows, R]).all():
                raise ValueError("参考覆盖点在候选区域密度下无有限权重")
            column = np.zeros(len(region))
            column[rows] = np.exp(2*log_f[rows]-log_q[rows, R]-log_r[rows])
            columns.append(column)
            labels.append(f"K/{name}/{R}")
    values = np.column_stack(columns)
    if not np.isfinite(values).all() or np.any(values.sum(axis=1) <= 0):
        raise FloatingPointError("参考原始积分溢出/下溢；不能裁剪")
    return values, labels


def laplace_kernels(reference_log_density, regional_log_density, log_weights, nodes, n, *, orders=(0, 1, 2, 3)):

    log_r, log_q, log_v = map(np.asarray, (reference_log_density, regional_log_density, log_weights))
    if log_r.shape != log_q.shape or log_r.shape != log_v.shape or n < 1:
        raise ValueError("Laplace 核输入不匹配")
    mask = np.isfinite(log_q)
    v = np.exp(log_v[mask])
    if not np.isfinite(v).all() or np.any(v <= 0):
        raise FloatingPointError("Laplace 核须有严格正有限生产权重")
    outputs, keys = [], []
    for t in nodes:
        if t <= 0:
            raise ValueError("Laplace 节点必须在参考开始前冻结且严格正")
        for k in orders:
            column = np.zeros(len(log_r))
            column[mask] = np.exp(log_q[mask]-log_r[mask]+k*log_v[mask]-t*v/n)
            outputs.append(column)
            keys.append((float(t), int(k)))
    return np.column_stack(outputs), keys


def laplace_kernel_ranges(nodes, n, weight_lower, weight_upper, density_ratio_upper, *, orders=(0, 1, 2, 3)):

    if n < 1 or not 0 < weight_lower <= weight_upper or density_ratio_upper <= 0 or not np.isfinite([weight_lower, weight_upper, density_ratio_upper]).all():
        raise ValueError("Laplace 核界需要有效的独立全域证书")
    ranges = []
    with _IV_LOCK:
        old = mp.iv.prec
        try:
            mp.iv.prec = 128
            for t in nodes:
                if t <= 0:
                    raise ValueError("Laplace节点须为正")
                s = mp.iv.mpf(float(t))/n
                for k in orders:
                    values = [mp.iv.mpf(float(weight_lower)), mp.iv.mpf(float(weight_upper))]
                    if k:
                        peak = k/s
                        if peak.b >= weight_lower and peak.a <= weight_upper:
                            values.append(peak)
                    upper = max(_iv_float(mp.iv.mpf(float(density_ratio_upper))*v**k*mp.iv.exp(-s*v), True) for v in values)
                    ranges.append((0.0, upper))
        finally:
            mp.iv.prec = old
    return np.asarray(ranges)


@dataclass
class RegionalLaw:

    values: np.ndarray
    probabilities: np.ndarray

    def __post_init__(self):
        self.values = np.asarray(self.values, dtype=float)
        self.probabilities = np.asarray(self.probabilities, dtype=float)
        if self.values.ndim != 1 or self.values.shape != self.probabilities.shape or np.any(self.values <= 0) or np.any(self.probabilities < 0) or not np.isfinite(self.values).all():
            raise ValueError("Laplace 求积测度需要严格正权重值和非负概率")
        if not np.isclose(self.probabilities.sum(), 1, rtol=1e-12, atol=1e-15):
            raise ValueError("求积概率必须显式归一；禁止静默修复原始核均值")

    def tilted(self, t, n):
        log_p = np.full(len(self.probabilities), -np.inf)
        positive = self.probabilities > 0
        log_p[positive] = np.log(self.probabilities[positive])
        logs = log_p-t*self.values/n
        log_a0 = logsumexp(logs)
        weights = np.exp(logs-log_a0)
        mu = float(weights @ self.values)
        centered = self.values-mu
        variance = float(weights @ (centered*centered))/n
        third = float(weights @ (centered**3))/(n*n)
        return float(n*log_a0), mu, variance, third


def laplace_node(law_C, law_O, n_C, n_O, population, t):
    lc, mc, vc, tc = law_C.tilted(t, n_C)
    lo, mo, vo, to = law_O.tilted(t, n_O)
    L = float(np.exp(lc+lo))
    a, b = 1-population, population
    difference = a*mc-b*mo
    variance = a*a*vc+b*b*vo
    H = L*(difference*difference+variance)
    expectation_u = mc+mo
    derivative = -L*(difference*difference*expectation_u+2*difference*(a*vc-b*vo)+expectation_u*variance+a*a*tc+b*b*to)
    return {"H": H, "H_derivative": derivative, "L_U": L, "L_U_derivative": -L*(mc+mo)}


def finite_sample_functionals(law_C, law_O, n_C, n_O, I_C, I_O, *, rt=RT, epsabs=1e-10):

    if min(n_C, n_O, I_C, I_O) <= 0:
        raise ValueError("有限样本函数量需要正积分和正配额")
    p = I_C/(I_C+I_O)
    scale = float(law_C.probabilities @ law_C.values+law_O.probabilities @ law_O.values)
    U_min, U_max = float(law_C.values.min()+law_O.values.min()), float(law_C.values.max()+law_O.values.max())
    epsilon = np.sqrt(epsabs/100)/U_max
    terminal = max(50., -np.log(epsabs)+20)/U_min
    if not np.isfinite([scale, U_max, terminal]).all() or epsilon <= 0:
        raise FloatingPointError("给定求积律的动态范围超出double积分能力")
    def mse_integrand(log_t):
        t = np.exp(log_t)/scale
        return t*t*laplace_node(law_C, law_O, n_C, n_O, p, t)["H"]
    mse, mse_error = quad(mse_integrand, np.log(epsilon*scale), np.log(terminal*scale), epsabs=epsabs, epsrel=1e-9, limit=250)
    end = laplace_node(law_C, law_O, n_C, n_O, p, terminal)
    mse_tail = max(p*p, (1-p)**2)*(epsilon*epsilon*U_max*U_max/2+end["L_U"]-terminal*end["L_U_derivative"])
    logs = []
    errors = []
    log_tail_bounds = []
    for law, n, target in ((law_C, n_C, I_C), (law_O, n_O, I_O)):
        normalized = RegionalLaw(law.values/target, law.probabilities)
        d_min, d_max = float(normalized.values.min()), float(normalized.values.max())
        lower_t = epsabs/(100*(1+d_max)*(1+np.log1p(d_max)))
        upper_t = max(50., -np.log(epsabs)+20)/min(1, d_min)
        if lower_t <= 0 or not np.isfinite(upper_t):
            raise FloatingPointError("log-moment 求积范围不可表示")
        lo_z, hi_z = np.log(lower_t), np.log(upper_t)
        def difference(log_t):
            t = np.exp(log_t)
            log_L = normalized.tilted(t, n)[0]

            return np.exp(-t)*np.expm1(log_L+t) if log_L+t < 700 else np.exp(log_L)-np.exp(-t)
        first, error1 = quad(lambda z: -difference(z), lo_z, hi_z, epsabs=epsabs, epsrel=1e-9, limit=250)
        second, error2 = quad(lambda z: 2*(np.euler_gamma+z)*difference(z), lo_z, hi_z, epsabs=epsabs, epsrel=1e-9, limit=250)
        logs.append((first, second))
        errors.append((error1, error2))
        deviation = max(abs(d_min-1), abs(d_max-1))
        first_tail = deviation*lower_t+exp1(upper_t)+exp1(d_min*upper_t)
        second_tail = 2*deviation*lower_t*(abs(np.euler_gamma+lo_z)+1)
        for rate in (1., d_min):
            second_tail += 2*((np.euler_gamma+hi_z)*exp1(rate*upper_t)+np.exp(-rate*upper_t)/(rate*upper_t))
        log_tail_bounds.append((float(first_tail), float(second_tail)))
    free_bias = -rt*(logs[0][0]-logs[1][0])
    free_mse = rt*rt*(logs[0][1]+logs[1][1]-2*logs[0][0]*logs[1][0])
    return {"population_mse": float(mse), "free_energy_bias": float(free_bias), "free_energy_mse": float(free_mse),
            "log_moments": logs, "quadrature_error_estimates": {"population": mse_error, "log": errors},
            "support_tail_bounds_for_supplied_law": {"population": float(mse_tail), "log": log_tail_bounds},
            "meaning": "finite_n_functional_of_supplied_quadrature_law_not_a_confidence_bound"}


def enclose_population_laplace(nodes, H_intervals, derivative_intervals, L_first, dL_first, L_last, dL_last, population):

    nodes = np.asarray(nodes, dtype=float)
    if len(nodes) < 2 or np.any(np.diff(nodes) <= 0) or nodes[0] <= 0:
        raise ValueError("需严格递增的事前冻结 Laplace 节点")
    lower, upper = 0.0, 0.0
    for i, (a, b) in enumerate(zip(nodes[:-1], nodes[1:])):
        h0, h1 = H_intervals[i], H_intervals[i+1]
        width = b-a

        slope = (h1.high-h0.high)/width
        upper += h0.high*(b*b-a*a)/2+slope*((b**3-a**3)/3-a*(b*b-a*a)/2)
        d0, d1 = derivative_intervals[i].low, derivative_intervals[i+1].high

        candidates = [(0.0, 0.0), (d0, h0.low-d0*a), (d1, h1.low-d1*b)]
        knots = [a, b]
        for j, (s1, c1) in enumerate(candidates):
            for s2, c2 in candidates[j+1:]:
                if s1 != s2:
                    cross = (c2-c1)/(s1-s2)
                    if a < cross < b:
                        knots.append(cross)
        knots = sorted(knots)
        for left, right in zip(knots[:-1], knots[1:]):
            middle = (left+right)/2
            slope, intercept = max(candidates, key=lambda line: line[0]*middle+line[1])
            lower += slope*(right**3-left**3)/3+intercept*(right*right-left*left)/2
    M = max(population*population, (1-population)**2)
    remainder = M*max(0, 1-L_first.low+nodes[0]*dL_first.high)+M*max(0, L_last.high-nodes[-1]*dL_last.low)
    return Interval(float(np.nextafter(max(0, lower), -np.inf)), float(np.nextafter(upper+remainder, np.inf)))
