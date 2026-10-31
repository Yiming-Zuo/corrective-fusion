from dataclasses import dataclass
import math
import numpy as np
from scipy.special import logsumexp, expit
import mpmath as mp

from .statistics import Interval, GAMMAS, _IV_LOCK, _iv_float, oscillation_parameters
from .calibration import folds_by_region
from ..molecules import molecule_id

RT = 0.59616
PRODUCTION_MENU = (128, 192, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096)
PLAN_Z = 3.8480790983635678
REGIONAL_AMPLITUDES = {"F1": (0.65, 0.50, 0.60, 0.50), "F2": (0.70, 0.50, 0.60, 0.50),
                       "F3": (0.75, 0.55, 0.60, 0.50), "F4": (0.80, 0.60, 0.60, 0.50)}


@dataclass(frozen=True)
class IndependentUniformLogLaw:
    amplitudes: tuple
    certificate_id: str
    provenance: str
    cv_count_per_region: int = 384

    def __post_init__(self):
        if not self.certificate_id or not self.provenance or not len(self.amplitudes) or not np.isfinite(self.amplitudes).all() or self.cv_count_per_region < 1:
            raise ValueError("区域律须有事前独立 Uniform 坐标律的来源证书")


def logmeanexp(x):
    return float(logsumexp(x)-np.log(len(x)))


def stratified_estimate(log_f, log_pre, phi, region, alpha, masses, *, k, rt=RT):

    log_f, log_pre, region = np.asarray(log_f), np.asarray(log_pre), np.asarray(region)
    phi, alpha, masses = np.asarray(phi), np.asarray(alpha), np.asarray(masses)
    if not np.isfinite(log_f).all() or not np.isfinite(log_pre).all() or not np.isfinite(phi).all():
        raise ValueError("生产 HF/密度/特征失败，不能删除、补点或置零")
    n = len(log_f)
    if n % 8 or k not in range(1, 8) or np.count_nonzero(region == 0) != n*k//8 or np.count_nonzero(region == 1) != n*(8-k)//8:
        raise ValueError("生产前缀必须具有冻结的正配额")
    expected_order = np.tile(np.r_[np.zeros(k, int), np.ones(8-k, int)], n//8)
    if not np.array_equal(region, expected_order):
        raise ValueError("生产样本必须保留每八点 C在前/O在后的取得顺序")
    if masses.shape != (2,) or np.any(masses <= 0) or not np.isfinite(masses).all():
        raise ValueError("非正或非有限区域常数")
    log_v = log_f-log_pre+phi @ alpha
    log_I = np.asarray([np.log(masses[R])+logmeanexp(log_v[region == R]) for R in (0, 1)])
    log_ratio = log_I[0]-log_I[1]
    p = float(expit(log_ratio))
    if p == 0 or p == 1:
        raise FloatingPointError("布居在当前精度下不可表示，保留失败而非裁剪")
    return {"population": p, "free_energy": float(-rt*log_ratio), "log_integrals": log_I,
            "log_raw_weights": log_v, "n": n, "counts": np.bincount(region, minlength=2), "k": k,
            "density_convention": "regional_with_respect_to_internal_dy"}


def _relative_capital(log_values, log_mu, omega, sign, n, zeta, kappa, b):
    v = np.exp(log_values-log_mu)
    low, high = np.exp(-omega), np.exp(omega)
    if sign == 1:
        ratio = (v-low)/(1-low)
    else:
        ratio = (high-v)/(high-1)
    factors = 1+GAMMAS[:, None]*(ratio[None, :]-1)
    if np.any(factors <= 0):
        return np.inf
    bm = logsumexp(np.log(factors).sum(axis=1))-np.log(16)
    if zeta is None:
        return float(bm)
    bernstein = sign*zeta*np.sum(v-1)-n*kappa*zeta*zeta/(2*(1-b*zeta/3))
    return float(np.logaddexp(bm, bernstein)-np.log(2))


def _relative_compare(log_values, log_mu, omega, sign, zeta, kappa, b, threshold):
    with _IV_LOCK:
        old = mp.iv.prec
        try:
            for bits in (128, 256, 512):
                mp.iv.prec = bits
                w = mp.iv.mpf(float(omega))
                lower, upper = mp.iv.exp(-w), mp.iv.exp(w)
                ratios = [mp.iv.exp(mp.iv.mpf(float(v))-mp.iv.mpf(float(log_mu))) for v in log_values]
                capital = mp.iv.mpf(0)
                for j in range(16):
                    gamma = mp.iv.mpf(2)**(-j-1)
                    log_bet = mp.iv.mpf(0)
                    for v in ratios:
                        normalized = (v-lower)/(1-lower) if sign == 1 else (upper-v)/(upper-1)
                        factor = 1-gamma+gamma*normalized
                        if factor.a <= 0:
                            return None
                        log_bet += mp.iv.log(factor)
                    capital += mp.iv.exp(log_bet)/16
                if zeta is not None:
                    zz, kk, bb = (mp.iv.mpf(float(x)) for x in (zeta, kappa, b))
                    exponent = sign*zz*sum(v-1 for v in ratios)-len(ratios)*kk*zz**2/(2*(1-bb*zz/3))
                    capital = (capital+mp.iv.exp(exponent))/2
                bound = mp.iv.mpf(float(threshold))
                if capital.a > bound.b:
                    return 1
                if capital.b < bound.a:
                    return -1
            return 0
        finally:
            mp.iv.prec = old


def general_log_mean_interval(log_values, oscillation, delta=0.0225):

    values = np.asarray(log_values, dtype=float)
    if not len(values) or not np.isfinite(values).all() or oscillation < 0 or not np.isfinite(oscillation):
        raise ValueError("部署区间需要有限正权重和事前确定性振幅证书")
    if oscillation == 0:
        if np.ptp(values) > 1e-12:
            raise ValueError("零振幅证书与非恒定权重矛盾")
        return Interval(float(values.min()), float(values.max())), {"epsilon": 0.0, "branch": "constant"}
    if np.ptp(values) > oscillation+1e-12:
        raise ValueError("观测权重违反全域振幅证书")
    if oscillation > 350:
        return Interval(-np.inf, np.inf, "range_too_wide"), {"epsilon": np.inf, "branch": "unresolved"}
    n, omega = len(values), float(oscillation)
    kappa, b, epsilon = oscillation_parameters(omega, n, delta)
    zeta = epsilon/(kappa+b*epsilon/3) if epsilon < 1 else None

    structural_left = float(values.max()-omega)
    structural_right = float(values.min()+omega)
    endpoints = [structural_left, structural_right]
    status = "ok"
    threshold = 2/delta
    for endpoint, sign in ((0, 1), (1, -1)):
        outside = endpoints[endpoint]
        if _relative_capital(values, outside, omega, sign, n, zeta, kappa, b) < np.log(threshold):
            continue
        lo, hi = structural_left, structural_right
        for _ in range(60):
            mid = (lo+hi)/2
            exceed = _relative_capital(values, mid, omega, sign, n, zeta, kappa, b) >= np.log(threshold)
            if exceed == (sign == 1):
                lo = mid
            else:
                hi = mid
            if hi-lo <= max(1, omega)*2**-52:
                break
        candidate = lo if sign == 1 else hi
        step = max(1, abs(candidate), omega)*2**-51
        for _ in range(32):
            candidate = max(structural_left, candidate-step) if sign == 1 else min(structural_right, candidate+step)
            if candidate == outside:
                break
            compared = _relative_compare(values, candidate, omega, sign, zeta, kappa, b, threshold)
            if compared == 1:
                break
            step *= 2
        else:
            candidate = outside
            status = "numerically_unresolved_outer_bound"
        endpoints[endpoint] = candidate
    if endpoints[0] > endpoints[1]:
        return Interval(structural_left, structural_right, "empty_mixed_set"), {"epsilon": epsilon, "branch": "BM_only" if zeta is None else "mixed"}
    return Interval(float(np.nextafter(endpoints[0], -np.inf)), float(np.nextafter(endpoints[1], np.inf)), status), {"epsilon": epsilon, "branch": "BM_only" if zeta is None else "mixed"}


def deployment_interval(log_raw_weights, region, log_constant_ratio_interval, *, oscillations=None, certificate_id=None, rt=RT):

    if oscillations is None or not certificate_id:
        return {"population": Interval(0, 1, "missing_range_certificate"), "free_energy": Interval(-np.inf, np.inf, "missing_range_certificate"), "half_width": np.inf, "status": "missing_range_certificate"}
    logs, region = np.asarray(log_raw_weights), np.asarray(region)
    means = [general_log_mean_interval(logs[region == R], oscillations[R]) for R in (0, 1)]
    a = log_constant_ratio_interval
    ratio = Interval(a.low+means[0][0].low-means[1][0].high, a.high+means[0][0].high-means[1][0].low)
    free_energy = Interval(float(np.nextafter(-rt*ratio.high, -np.inf)), float(np.nextafter(-rt*ratio.low, np.inf)))
    population = Interval(float(np.nextafter(expit(ratio.low), 0.0)), float(np.nextafter(expit(ratio.high), 1.0)))
    return {"population": population, "free_energy": free_energy, "half_width": free_energy.width/2,
            "status": "ok" if all(x[0].status == "ok" for x in means) else "numerically_unresolved_outer_bound",
            "certificate_id": certificate_id, "regional": means}


def regional_law_deployment_interval(cv_log_v, cv_region, production_log_v, production_region,
                                     base_mass_intervals, production_mass_intervals, base_log_ratio_interval,
                                     *, alpha_norm, law, production_failed=False, rt=RT):

    if not isinstance(law, IndependentUniformLogLaw):
        raise ValueError("未建立事前独立 Uniform 区域律，不允许启用此分支")
    cv, cr = np.asarray(cv_log_v), np.asarray(cv_region)
    pv, pr = np.asarray(production_log_v), np.asarray(production_region)
    if not np.isfinite(cv).all() or not 0 <= alpha_norm <= 2+1e-12:
        raise ValueError("区域律锚点失败或系数超出合同")
    amplitudes = np.asarray(law.amplitudes, dtype=float)
    with _IV_LOCK:
        previous = mp.iv.prec
        try:
            mp.iv.prec = 128
            vectors = [mp.iv.mpf(float(v)) for v in amplitudes]
            sigma_iv = sum(v*v for v in vectors)/3
            cv_iv = sum(mp.iv.log((mp.iv.exp(v)-mp.iv.exp(-v))/(2*v)) for v, original in zip(vectors, amplitudes) if original != 0)
            if not isinstance(cv_iv, type(mp.iv.mpf(0))):
                cv_iv = mp.iv.mpf(cv_iv)
            sigma2 = _iv_float(sigma_iv, True) if np.any(amplitudes) else 0.0
            cv_lower, cv_upper = _iv_float(cv_iv, False), _iv_float(cv_iv, True)
            c_v = (cv_lower+cv_upper)/2
            cv_error = max(c_v-cv_lower, cv_upper-c_v)
        finally:
            mp.iv.prec = previous
    amp = float(np.sum(np.abs(amplitudes)))
    delta = 0.0225
    log_threshold = np.log(2/delta)
    n = law.cv_count_per_region
    t_fixed = np.sqrt(2*np.log(4/delta)/(n*sigma2)) if sigma2 else 0.0
    with _IV_LOCK:
        previous = mp.iv.prec
        try:
            mp.iv.prec = 128
            tf = mp.iv.mpf(float(t_fixed))
            radius = _iv_float((mp.iv.log(4/mp.iv.mpf(delta))+n*tf*tf*mp.iv.mpf(sigma2)/2)/(n*tf), True)+cv_error if sigma2 else 0.0
        finally:
            mp.iv.prec = previous
    regional, anchors = [], []
    for R in (0, 1):
        rows = cv[cr == R]
        if len(rows) != n:
            raise ValueError("区域律的 C/V 行数与事前 n 不一致")
        z = rows+c_v
        with _IV_LOCK:
            previous = mp.iv.prec
            try:
                mp.iv.prec = 128
                exact_mean = sum(mp.iv.mpf(float(row)) for row in rows)/n+mp.iv.mpf(float(c_v))
                anchor = Interval(_iv_float(exact_mean-mp.iv.mpf(float(radius)), False),
                                  _iv_float(exact_mean+mp.iv.mpf(float(radius)), True))
            finally:
                mp.iv.prec = previous
        anchors.append(anchor)
        if production_failed or not np.isfinite(pv).all() or sigma2 == 0:
            regional.append(anchor)
            continue
        prod = pv[pr == R]
        log_a_low = np.log(production_mass_intervals[R].low/base_mass_intervals[R].high)
        log_a_high = np.log(production_mass_intervals[R].high/base_mass_intervals[R].low)
        cv_lower, cv_upper = np.exp(-amp-c_v), np.exp(amp-c_v)
        wide = 2*amp+2*alpha_norm
        prod_lower = max(np.exp(-wide), cv_lower*np.exp(-2*alpha_norm))
        prod_upper = min(np.exp(wide), cv_upper*np.exp(2*alpha_norm))
        lower = np.r_[np.full(n, cv_lower), np.full(len(prod), prod_lower)]
        upper = np.r_[np.full(n, cv_upper), np.full(len(prod), prod_upper)]

        def capital(theta, sign, log_a):
            relative = np.exp(np.r_[rows, prod+log_a]-theta)
            normalized = (relative-lower)/(1-lower) if sign == 1 else (upper-relative)/(upper-1)
            factors = 1+GAMMAS[:, None]*(normalized[None, :]-1)
            if np.any(factors <= 0):
                return np.inf
            bm = logsumexp(np.log(factors).sum(axis=1))-np.log(16)
            log_e = sign*t_fixed*np.sum(z-theta)-n*t_fixed*t_fixed*sigma2/2-n*t_fixed*cv_error
            return float(np.logaddexp(bm, log_e)-np.log(2))

        def certified_compare(theta, sign, log_a):
            with _IV_LOCK:
                old = mp.iv.prec
                try:
                    for bits in (128, 256, 512):
                        mp.iv.prec = bits
                        theta_iv = mp.iv.mpf(float(theta))
                        ratios_iv = [mp.iv.exp(mp.iv.mpf(float(x))-theta_iv) for x in np.r_[rows, prod+log_a]]
                        capital_iv = mp.iv.mpf(0)
                        for j in range(16):
                            gamma_iv = mp.iv.mpf(2)**(-j-1)
                            log_bet = mp.iv.mpf(0)
                            for value, lower_i, upper_i in zip(ratios_iv, lower, upper):
                                ell, uu = mp.iv.mpf(float(lower_i)), mp.iv.mpf(float(upper_i))
                                normalized_iv = (value-ell)/(1-ell) if sign == 1 else (uu-value)/(uu-1)
                                factor = 1-gamma_iv+gamma_iv*normalized_iv
                                if factor.a <= 0:
                                    return None
                                log_bet += mp.iv.log(factor)
                            capital_iv += mp.iv.exp(log_bet)/16
                        tf = mp.iv.mpf(float(t_fixed))
                        exponent = sign*tf*sum(mp.iv.mpf(float(value))+mp.iv.mpf(float(c_v))-theta_iv for value in rows)-n*tf*tf*mp.iv.mpf(float(sigma2))/2-n*tf*mp.iv.mpf(float(cv_error))
                        mixture = (capital_iv+mp.iv.exp(exponent))/2
                        bound = mp.iv.mpf(float(2/delta))
                        if mixture.a > bound.b:
                            return 1
                        if mixture.b < bound.a:
                            return -1
                    return 0
                finally:
                    mp.iv.prec = old


        endpoints = [anchor.low, anchor.high]
        for endpoint, sign, log_a in ((0, 1, log_a_low), (1, -1, log_a_high)):
            logs = np.r_[rows, prod+log_a]
            structural_low = float(np.max(logs-np.log(upper)))
            structural_high = float(np.min(logs-np.log(lower)))
            lo, hi = max(anchor.low, structural_low), min(anchor.high, structural_high)
            if lo > hi:
                endpoints = [anchor.low, anchor.high]
                break
            outside = lo if sign == 1 else hi
            if capital(outside, sign, log_a) < log_threshold:
                endpoints[endpoint] = outside
                continue
            for _ in range(60):
                mid = (lo+hi)/2
                exceed = capital(mid, sign, log_a) >= log_threshold
                if exceed == (sign == 1):
                    lo = mid
                else:
                    hi = mid
                if hi-lo <= 2**-52*max(1, abs(mid)):
                    break
            candidate = lo if sign == 1 else hi
            step = 2**-51*max(1, abs(candidate))
            for _ in range(32):
                candidate = max(outside, candidate-step) if sign == 1 else min(outside, candidate+step)
                if candidate == outside or certified_compare(candidate, sign, log_a) == 1:
                    break
                step *= 2
            else:
                candidate = anchor.low if sign == 1 else anchor.high
            endpoints[endpoint] = float(np.nextafter(candidate, -np.inf if sign == 1 else np.inf))
        if endpoints[0] > endpoints[1]:
            endpoints = [anchor.low, anchor.high]
        regional.append(Interval(*endpoints))
    log_ratio = Interval(base_log_ratio_interval.low+regional[0].low-regional[1].high,
                         base_log_ratio_interval.high+regional[0].high-regional[1].low)
    free = Interval(float(np.nextafter(-rt*log_ratio.high, -np.inf)), float(np.nextafter(-rt*log_ratio.low, np.inf)))
    population = Interval(float(np.nextafter(expit(log_ratio.low), 0.0)), float(np.nextafter(expit(log_ratio.high), 1.0)))
    return {"population": population, "free_energy": free, "half_width": free.width/2,
            "status": "stored_CV_anchor" if production_failed else "mixed_regional_law_interval",
            "regional_log_anchors": anchors, "regional": regional, "certificate_id": law.certificate_id,
            "uses_research_reference": False}


def _ratio_upper(log_v, phi, alpha):
    shift = float(np.max(log_v))
    x1 = np.exp(log_v-shift)
    x2 = x1*x1*np.exp(phi @ alpha)
    x = np.column_stack((x1, x2))
    mean = x.mean(axis=0)
    if mean[0] <= 0 or len(x) < 2:
        raise ValueError("规划矩无效")
    ratio = mean[1]/mean[0]**2
    gradient = np.asarray([-2*mean[1]/mean[0]**3, 1/mean[0]**2])
    variance = float(gradient @ np.cov(x, rowvar=False, ddof=1) @ gradient/len(x))
    if variance < -1e-12:
        raise ValueError("规划 delta-method 方差为负")
    return float(ratio+PLAN_Z*np.sqrt(max(0, variance)))


def _max_polynomial(low, high, power_p, power_one):
    points = [low, high]
    critical = power_p/(power_p+power_one)
    if low <= critical <= high:
        points.append(critical)
    return max(p**power_p*(1-p)**power_one for p in points)


def plan_sample_size(candidate, data, dictionary, candidate_mass_intervals, base_mass_intervals, *, molecule, calibration_log_ratio_radius, menu=PRODUCTION_MENU, numerical_error=0.002, rt=RT):

    molecule = molecule_id(molecule)
    if data.role != "calibration":
        raise ValueError("n* 只能从 calibration 选择；validation/production 不允许重选")
    if molecule not in REGIONAL_AMPLITUDES:
        raise ValueError("规划需要明确的登记分子；测试可显式选登记工作模型")
    phi = candidate.features(dictionary, data)
    log_v = data.log_f-data.log_pre
    folds = folds_by_region(data.region, data.sample_ids)
    kappa = []
    fold_coefficients = [np.zeros(0) for _ in range(4)] if candidate.name == "base" else candidate.fold_alpha
    if len(fold_coefficients) != 4:
        raise ValueError("规划需要选中网格的四个既有折拟合，不能重拟或忽略")
    for R in (0, 1):
        rows = data.region == R
        values = [_ratio_upper(log_v[rows], phi[rows], candidate.alpha)]
        for f, fold_alpha in enumerate(fold_coefficients):
            test = rows & (folds == f)
            distance = float(np.sum(np.abs(candidate.alpha-fold_alpha)))
            values.append(np.exp(distance)*_ratio_upper(log_v[test], phi[test], fold_alpha))
        z_upper = 1.0 if candidate.name == "base" else candidate_mass_intervals[R].high/base_mass_intervals[R].low
        mismatch = z_upper*max(values)-1
        if mismatch < 0 or not np.isfinite(mismatch):
            return {"n_star": None, "status": "planning_moment_incompatible", "raw_kappa_upper": mismatch, "rows": []}
        kappa.append(mismatch)

    shift = float(np.max(log_v))
    regional_I = []
    for R in (0, 1):
        values = np.exp(log_v[data.region == R]-shift)
        mean = float(np.mean(values))
        radius = PLAN_Z*float(np.std(values, ddof=1))/np.sqrt(len(values))
        regional_I.append((max(0, mean-radius)*base_mass_intervals[R].low,
                           (mean+radius)*base_mass_intervals[R].high))
    low_denominator = regional_I[0][0]+regional_I[1][1]
    high_denominator = regional_I[0][1]+regional_I[1][0]
    p_low = regional_I[0][0]/low_denominator if low_denominator > 0 else 0.0
    p_high = regional_I[0][1]/high_denominator if high_denominator > 0 else 1.0
    amplitudes = np.asarray(REGIONAL_AMPLITUDES[molecule])
    r_m = np.sqrt(2*(np.sum(amplitudes*amplitudes)/3)*np.log(4/0.0225)/384)
    d_z = 0.002
    epsilon_p = np.tanh((d_z+2*numerical_error/rt)/4)
    h_plan = rt*(2*r_m+calibration_log_ratio_radius)+2*numerical_error
    results = []
    selected = None
    for n in menu:
        if n % 8:
            raise ValueError("样本菜单每项必须是8的倍数")
        a = kappa[0]/(n*candidate.k/8)
        b = kappa[1]/(n*(8-candidate.k)/8)
        variance = (a+b)*_max_polynomial(p_low, p_high, 2, 2)
        bias_p = max(b*_max_polynomial(p_low, p_high, 1, 2), a*_max_polynomial(p_low, p_high, 2, 1))
        mse = (np.sqrt(variance+(bias_p+0.001)**2)+epsilon_p)**2
        bias_f = rt*max(a, b)/2+rt*d_z+2*numerical_error
        passes = mse <= 4e-4 and bias_f <= 0.05 and h_plan <= 0.15
        results.append({"n": n, "mse_plan": float(mse), "free_energy_bias_plan": float(bias_f), "half_width_proxy": float(h_plan), "qualifies": bool(passes)})
        if passes and selected is None:
            selected = n
    return {"n_star": selected, "status": "ok" if selected is not None else "no_nstar", "rows": results,
            "kappa_upper": kappa, "population_interval_working": [p_low, p_high],
            "meaning": "fixed_working_model_not_final_interval_certificate"}
