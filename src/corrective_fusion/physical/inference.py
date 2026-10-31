from dataclasses import dataclass, field
import heapq
import time
import numpy as np
import mpmath as mp

from .statistics import Interval, bounded_mean_interval, _IV_LOCK, _iv_float


@dataclass
class WeightRangeCertificate:
    log_v_bounds: np.ndarray
    certificate_id: str
    provenance: str

    def __post_init__(self):
        self.log_v_bounds = np.asarray(self.log_v_bounds, dtype=float)
        if self.log_v_bounds.shape != (2, 2) or not np.isfinite(self.log_v_bounds).all() or np.any(self.log_v_bounds[:, 0] > self.log_v_bounds[:, 1]):
            raise ValueError("范围证书须给每区 log(f_H/q_pre) 的确定全域界")
        if not self.certificate_id or not self.provenance:
            raise ValueError("范围证书必须记录来源，不能由当前样本极差构造")


def _iv(interval):
    return mp.iv.mpf([interval.low, interval.high])


@dataclass
class ValidationSet:
    raw_I: tuple
    raw_K: dict
    base_masses: tuple
    candidate_masses: dict
    quotas: dict
    log_scale: float = 0.0
    certificate_id: str = ""
    status: str = "ok"
    timings: dict = field(default_factory=dict)

    def _risk(self, name):
        I = [_iv(self.base_masses[R])*_iv(self.raw_I[R]) for R in (0, 1)]
        K = [_iv(self.base_masses[R])*_iv(self.candidate_masses[name][R])*_iv(self.raw_K[name][R]) for R in (0, 1)]
        lam = mp.iv.mpf(float(self.quotas[name]))
        return (I[1]**2*(K[0]-I[0]**2)/lam+I[0]**2*(K[1]-I[1]**2)/(1-lam))/(I[0]+I[1])**4

    def risk_interval(self, name):
        with _IV_LOCK:
            old = mp.iv.prec
            try:
                mp.iv.prec = 128
                result = self._risk(name)
                return Interval(_iv_float(result, False), _iv_float(result, True))
            finally:
                mp.iv.prec = old

    def difference_interval(self, name, comparator, factor=0.95, *, max_boxes=4096):

        with _IV_LOCK:
            old = mp.iv.prec
            try:
                mp.iv.prec = 128
                if name == comparator:
                    result = (1-mp.iv.mpf(float(factor)))*self._risk(name)
                    return Interval(_iv_float(result, False), _iv_float(result, True))


                bounds = tuple((z.low, z.high) for z in (*self.base_masses, *self.raw_I))
                if min(x[0] for x in bounds) <= 0:
                    return Interval(-np.inf, np.inf, "nonpositive_joint_denominator")
                lam_a, lam_b = self.quotas[name], self.quotas[comparator]
                la_iv, lb_iv, factor_iv = (mp.iv.mpf(float(z)) for z in (lam_a, lam_b, factor))
                coefficient = 1/la_iv+1/(1-la_iv)-factor_iv*(1/lb_iv+1/(1-lb_iv))

                def evaluate(box):
                    x, y, u, v = [mp.iv.mpf(pair) for pair in box]
                    base = (x, y)
                    G = []
                    for R in (0, 1):
                        Aa = base[R] if name == "base" else mp.iv.mpf(float(self.candidate_masses[name][R].high))
                        Ab = base[R] if comparator == "base" else mp.iv.mpf(float(self.candidate_masses[comparator][R].low))
                        qa, qb = (lam_a, lam_b) if R == 0 else (1-lam_a, 1-lam_b)
                        G.append(Aa*mp.iv.mpf(float(self.raw_K[name][R].high))/qa-
                                 mp.iv.mpf(float(factor))*Ab*mp.iv.mpf(float(self.raw_K[comparator][R].low))/qb)
                    return (y*y*v*v*x*G[0]+x*x*u*u*y*G[1]-coefficient*x*x*y*y*u*u*v*v)/(x*u+y*v)**4

                initial = evaluate(bounds)
                initial_low, initial_high = _iv_float(initial, False), _iv_float(initial, True)
                if initial_high < 0 or all(lo == hi for lo, hi in bounds):
                    return Interval(initial_low, initial_high)
                heap, serial = [(-initial_high, 0, bounds)], 0
                best_lower = -np.inf
                scales = np.asarray([max(hi-lo, np.finfo(float).tiny) for lo, hi in bounds])
                for _ in range(max_boxes):
                    upper, _, box = heapq.heappop(heap)
                    upper = -upper
                    midpoint = tuple(((lo+hi)/2, (lo+hi)/2) for lo, hi in box)
                    witness = evaluate(midpoint)
                    best_lower = max(best_lower, _iv_float(witness, False))
                    global_upper = max(upper, -heap[0][0] if heap else -np.inf)
                    if global_upper < 0 or best_lower >= 0:
                        return Interval(min(initial_low, best_lower), global_upper)
                    widths = np.asarray([hi-lo for lo, hi in box])/scales
                    axis = int(np.argmax(widths))
                    lo, hi = box[axis]
                    mid = (lo+hi)/2
                    if mid == lo or mid == hi:
                        return Interval(initial_low, global_upper, "numerically_unresolved_joint_image")
                    for interval in ((lo, mid), (mid, hi)):
                        child = list(box); child[axis] = interval; child = tuple(child)
                        value = evaluate(child)
                        serial += 1
                        heapq.heappush(heap, (-_iv_float(value, True), serial, child))
                return Interval(initial_low, -heap[0][0], "joint_image_budget_exhausted")
            finally:
                mp.iv.prec = old


def build_validation_set(data, dictionary, candidates, mass_intervals, *, range_certificate, delta=1/360, scope_groups=20):
    started = time.perf_counter()
    data.validate()
    if data.role != "validation":
        raise ValueError("独立采用只接受 validation 查询")
    if not {"base", "ss", "mv"}.issubset(candidates):
        raise ValueError("嵌套采用必须有三个已冻结候选")
    if range_certificate is None:
        elapsed = time.perf_counter()-started
        return ValidationSet((), {}, (), {}, {}, status="missing_range_certificate",
                             timings={"common": elapsed, "raw_I": 0.0, "per_candidate": {}, "elapsed": elapsed})
    ranges = range_certificate.log_v_bounds
    shift = float(np.max(ranges[:, 1]))
    log_v = data.log_f-data.log_pre
    delta_component = delta/(scope_groups*8)
    raw_I, raw_K = [], {name: [] for name in ("base", "ss", "mv")}
    raw_i_seconds, per_candidate = 0.0, {name: 0.0 for name in raw_K}
    blocks = dictionary.blocks(data.y, data.source_u, data.log_pre, data.log_jac, data.region)
    feature_cache = {}
    for name in raw_K:
        before = time.perf_counter()
        c = candidates[name]
        feature_cache[name] = np.zeros((len(data.y), 0)) if name == "base" else dictionary.assemble(
            blocks, c.source, c.beta_index, c.bandwidth_index, c.variant)
        per_candidate[name] += time.perf_counter()-before
    for R in (0, 1):
        rows = data.region == R
        actual = log_v[rows]
        if np.any(actual < ranges[R, 0]-1e-12) or np.any(actual > ranges[R, 1]+1e-12):
            raise ValueError("HF 验证值违反独立全域范围证书")
        values = np.exp(actual-shift)
        low, high = np.exp(ranges[R]-shift)
        if np.any(values == 0) or low == 0:
            raise FloatingPointError("验证原始均值在double范围下溢；不能置零或裁剪")
        before = time.perf_counter()
        raw_I.append(bounded_mean_interval(values, float(np.nextafter(low, 0)), float(np.nextafter(high, np.inf)), delta_component))
        raw_i_seconds += time.perf_counter()-before
        for name in ("base", "ss", "mv"):
            before = time.perf_counter()
            candidate = candidates[name]
            phi = feature_cache[name]
            r = float(np.sum(np.abs(candidate.alpha)))
            exponent = phi[rows] @ candidate.alpha
            second = np.exp(2*(actual-shift)+exponent)
            bounds = np.exp([2*(ranges[R, 0]-shift)-r, 2*(ranges[R, 1]-shift)+r])
            if np.any(second == 0) or not np.isfinite(second).all() or bounds[0] == 0:
                raise FloatingPointError("验证二阶矩不可表示")
            raw_K[name].append(bounded_mean_interval(second, float(np.nextafter(bounds[0], 0)), float(np.nextafter(bounds[1], np.inf)), delta_component))
            per_candidate[name] += time.perf_counter()-before
    elapsed = time.perf_counter()-started
    timings = {"common": max(0.0, elapsed-raw_i_seconds-sum(per_candidate.values())), "raw_I": raw_i_seconds,
               "per_candidate": per_candidate, "elapsed": elapsed}
    return ValidationSet(tuple(raw_I), {k: tuple(v) for k, v in raw_K.items()}, tuple(mass_intervals["base"]),
                         {name: tuple(mass_intervals[name]) for name in ("base", "ss", "mv")},
                         {name: candidates[name].k/8 for name in ("base", "ss", "mv")}, shift,
                         range_certificate.certificate_id, timings=timings)


def nested_adoption(candidates, joint_set):

    started = time.perf_counter()
    if joint_set is None or joint_set.status != "ok":
        return {"baseline": "base", "multiview": "base", "status": "validation_unresolved",
                "baseline_adopted": False, "multiview_adopted": False, "comparisons": {},
                "costs_retained": True, "comparison_seconds": {},
                "validation_timings": {} if joint_set is None else joint_set.timings,
                "decision_common_seconds": time.perf_counter()-started}
    comparisons = {}
    comparison_seconds = {}
    baseline = "base"
    if candidates["ss"].status == "ok":
        before = time.perf_counter()
        comparisons["ss_vs_base"] = joint_set.difference_interval("ss", "base").to_dict()
        comparison_seconds["ss_vs_base"] = time.perf_counter()-before
        if comparisons["ss_vs_base"]["high"] < 0:
            baseline = "ss"
    deployed = baseline
    if candidates["mv"].status == "ok":
        before = time.perf_counter()
        comparisons["mv_vs_"+baseline] = joint_set.difference_interval("mv", baseline).to_dict()
        comparison_seconds["mv_vs_"+baseline] = time.perf_counter()-before
        if comparisons["mv_vs_"+baseline]["high"] < 0:
            deployed = "mv"
    return {"baseline": baseline, "multiview": deployed, "status": "ok",
            "baseline_adopted": baseline == "ss", "multiview_adopted": deployed == "mv",
            "comparisons": comparisons, "costs_retained": True,
            "comparison_seconds": comparison_seconds, "validation_timings": joint_set.timings,
            "decision_common_seconds": max(0.0, time.perf_counter()-started-sum(comparison_seconds.values()))}


def stratified_risk(I, K, quota):
    I, K = np.asarray(I, dtype=float), np.asarray(K, dtype=float)
    if I.shape != (2,) or K.shape != (2,) or np.any(I <= 0) or not 0 < quota < 1:
        raise ValueError("分层风险需要正积分及正配额")
    sigma2 = K-I*I

    return float((I[1]**2*sigma2[0]/quota+I[0]**2*sigma2[1]/(1-quota))/(I.sum()**4))


def stratified_free_energy_risk(I, K, quota, rt=0.59616):

    I, K = np.asarray(I, dtype=float), np.asarray(K, dtype=float)
    if (I.shape != (2,) or K.shape != (2,) or not np.isfinite(I).all() or not np.isfinite(K).all()
            or np.any(I <= 0) or not 0 < quota < 1 or not np.isfinite(rt) or rt <= 0):
        raise ValueError("自由能分层风险需要有限原始矩、正积分、正配额和正RT")

    relative_variance = K/I/I-1
    return float(rt*rt*(relative_variance[0]/quota+relative_variance[1]/(1-quota)))
