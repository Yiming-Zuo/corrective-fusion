from dataclasses import dataclass, field
import math
import time

import numpy as np
import torch


def open_uniform(rng, shape):
    u = rng.random(shape)

    return np.clip(u, np.finfo(float).eps / 2, 1 - np.finfo(float).eps / 2)


class FrozenBase:
    def __init__(self, flow, domain, wide_weight=0.02):
        if not 0 < wide_weight < 1:
            raise ValueError("宽覆盖混合权重须严格位于0和1之间")
        self.flow, self.domain, self.wide_weight = flow, domain, float(wide_weight)
        self.lower = np.asarray(domain.lower, dtype=float)
        self.upper = np.asarray(domain.upper, dtype=float)
        self.periodic = np.asarray(domain.periodic, dtype=bool)
        self.dimension = domain.dimension
        self.uniform_dimension = self.dimension + 1
        if self.lower.shape != (self.dimension,) or np.any(self.upper <= self.lower):
            raise ValueError("非法内部坐标盒")
        self.log_volume = float(np.log(self.upper - self.lower).sum())
        if flow.dimension != self.dimension:
            raise ValueError("flow 与 domain 的维度不同")
        if not np.array_equal(flow.lower.cpu().numpy(), self.lower) or not np.array_equal(flow.upper.cpu().numpy(), self.upper):
            raise ValueError("flow 边界与冻结 domain 不一致")
        if not np.array_equal(flow.periodic.cpu().numpy(), self.periodic):
            raise ValueError("flow 周期坐标与 domain 不一致")
        flow.eval()
        for parameter in flow.parameters():
            parameter.requires_grad_(False)

    def map_uniform(self, u):
        u = np.asarray(u, dtype=float)
        if u.ndim != 2 or u.shape[1] != self.uniform_dimension or np.any((u <= 0) | (u >= 1)):
            raise ValueError("混合 transport 输入须为(n,D+1)开区间 uniform")
        with torch.no_grad():
            y, _ = self.flow.map_uniform(u[:, 1:])
        y = y.cpu().numpy()
        wide = u[:, 0] < self.wide_weight
        y[wide] = self.lower + (self.upper - self.lower) * u[wide, 1:]
        return y

    def sample_pre(self, n, rng):
        if n < 0:
            raise ValueError("样本数不能为负")
        return self.map_uniform(open_uniform(rng, (n, self.uniform_dimension)))

    def log_pre(self, y):
        y = np.asarray(y, dtype=float)
        inside = np.all((y >= self.lower) & (y <= self.upper) & np.isfinite(y), axis=-1)
        with torch.no_grad():
            flow_log = self.flow.log_prob(y).cpu().numpy()
        wide_log = np.where(inside, -self.log_volume, -np.inf)
        return np.logaddexp(math.log1p(-self.wide_weight) + flow_log,
                            math.log(self.wide_weight) + wide_log)

    def log_regional(self, y, features_fn, alpha, region, log_constant):
        alpha = validate_alpha(alpha)
        y = np.asarray(y, float)
        valid = np.asarray(self.domain.valid(y), bool)
        regions = np.asarray(self.domain.region(y), int)
        eligible = valid & (regions == region)
        result = np.full(len(y), -np.inf)
        if not np.isfinite(log_constant):
            raise ValueError("区域密度必须提供独立估计并传播误差的 log A_R")
        if eligible.any():
            phi = evaluate_features(features_fn, y[eligible], len(alpha))
            result[eligible] = self.log_pre(y[eligible]) - phi @ alpha - log_constant
        return result


@dataclass
class AntitheticBank:
    uniform: np.ndarray
    y: np.ndarray
    valid: np.ndarray
    region: np.ndarray
    ids: np.ndarray
    counters: dict = field(default_factory=dict)


def antithetic_pre_bank(base, pairs, rng, start_id=0):
    if pairs < 1:
        raise ValueError("bank须含完整的正数对数")
    start = time.perf_counter()
    u = open_uniform(rng, (pairs, base.uniform_dimension))
    paired_uniform = np.stack((u, 1 - u), axis=1)
    y = base.map_uniform(paired_uniform.reshape(2 * pairs, -1))
    valid = np.asarray(base.domain.valid(y), dtype=bool)
    region = np.asarray(base.domain.region(y), dtype=int)
    region = np.where(valid, region, -1)
    return AntitheticBank(u, y.reshape(pairs, 2, -1), valid.reshape(pairs, 2), region.reshape(pairs, 2),
                          np.arange(start_id, start_id + 2 * pairs).reshape(pairs, 2),
                          {"pre_proposals": 2 * pairs, "mask_evaluations": 2 * pairs,
                           "legal_points": int(valid.sum()), "wall_seconds": time.perf_counter() - start})


def iter_antithetic_bank(base, pairs, rng, chunk_pairs=8192, start_id=0):

    if chunk_pairs < 1:
        raise ValueError("chunk_pairs须为正")
    done = 0
    while done < pairs:
        count = min(chunk_pairs, pairs - done)
        yield antithetic_pre_bank(base, count, rng, start_id + 2 * done)
        done += count


@dataclass
class SampleBatch:
    y: np.ndarray
    ids: np.ndarray
    counters: dict
    region: int
    stream_id: str = ""
    status: str = "complete"
    requested: int | None = None
    failure: dict | None = None


class SamplerFailed(RuntimeError):
    def __init__(self, message, partial):
        super().__init__(message)
        self.partial = partial


class SamplingExhausted(SamplerFailed):
    pass


def validate_alpha(alpha):
    alpha = np.asarray(alpha, dtype=float)
    if alpha.ndim != 1 or not np.all(np.isfinite(alpha)) or np.linalg.norm(alpha, 1) > 2 + 1e-12:
        raise ValueError("倾斜系数须有限且L1范数不超过2")
    return alpha


def evaluate_features(features_fn, y, dimension):
    if dimension == 0 or len(y) == 0:
        return np.empty((len(y), dimension))
    phi = np.asarray(features_fn(y), dtype=float)
    if phi.shape != (len(y), dimension) or not np.all(np.isfinite(phi)) or np.any(np.abs(phi) > 1 + 1e-12):
        raise ValueError("候选特征必须是形状正确的有限[-1,1]值，不作裁剪修复")
    return phi


def _feature_cost(function, actual, dimension, n):
    report = getattr(function, "last_cost", {}) if dimension and n else {}
    requested = float(report.get("requested_source_seconds", 0.))
    executed = float(report.get("executed_source_seconds", 0.))
    if min(requested, executed) < 0 or not np.isfinite([requested, executed]).all():
        raise ValueError("来源事件成本必须有限非负")
    charged = actual - executed + requested
    if charged < -1e-9 * max(1., actual, requested, executed):
        raise ValueError("来源执行时间超过feature实际计时且无法形成非负独立部署费用")
    return {"feature_actual_seconds": actual, "feature_seconds": max(0., charged),
            "requested_source_seconds": requested, "executed_source_seconds": executed}


def _check_rejection_request(targets, region, chunk_size, max_proposals):
    if region not in (0, 1) or not isinstance(chunk_size, (int, np.integer)) or isinstance(chunk_size, bool) or chunk_size < 1:
        raise ValueError("非法区域或chunk大小")
    if any(isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 0 for n in targets) or sum(targets) == 0:
        raise ValueError("采样目标须为非负整数，且至少一方为正")
    if max_proposals is not None and (isinstance(max_proposals, bool) or not isinstance(max_proposals, (int, np.integer)) or max_proposals < 1):
        raise ValueError("max_proposals须为None（精确无截断）或正整数")


def _counter():
    return {"pre_proposals": 0, "mask_evaluations": 0, "feature_evaluations": 0,
            "tilt_rejections": 0, "accepted": 0, "extra_accepted": 0,
            "illegal_rejections": 0, "other_region_rejections": 0,
            "feature_failures": 0, "failed_feature_points": 0, "proposal_trace": []}


def _failure_cost(function, actual, dimension, n, previous_report):
    current = getattr(function, "last_cost", None)
    if current is not previous_report and isinstance(current, dict):
        try:
            return {**_feature_cost(function, actual, dimension, n), "failure_cost_scope": "actual_and_available_source_request_events"}
        except (ValueError, TypeError, KeyError):
            pass
    return {"feature_actual_seconds": actual, "feature_seconds": actual,
            "requested_source_seconds": 0., "executed_source_seconds": 0.,
            "failure_cost_scope": "measured_failed_call; source_request_breakdown_unavailable"}


def _sample_streams(base, functions, alphas, targets, region, rng, *, max_proposals,
                    chunk_size, start_id, stream_id):
    _check_rejection_request(targets, region, chunk_size, max_proposals)
    alphas = [validate_alpha(alpha) for alpha in alphas]
    norms = [np.linalg.norm(alpha, 1) for alpha in alphas]
    count = [0 for _ in targets]
    data, identifiers = [[] for _ in targets], [[] for _ in targets]
    counters = [_counter() for _ in targets]
    failures = [None for _ in targets]
    draws, started = 0, time.perf_counter()
    while True:
        active = [i for i in range(len(targets)) if failures[i] is None and count[i] < targets[i]]
        if not active:
            break
        if max_proposals is not None and draws >= max_proposals:
            for i in active:
                failures[i] = {"kind": "proposal_cap", "limit": int(max_proposals),
                               "requested": int(targets[i]), "accepted": count[i]}
            break
        size = chunk_size if max_proposals is None else min(chunk_size, max_proposals-draws)
        proposal_ids = np.arange(start_id+draws, start_id+draws+size)
        parts = {"base_map_seconds": 0., "random_seconds": 0., "screening_seconds": 0.}
        y, mask_attempted = None, False
        stage_name, stage_start = "base_map_seconds", time.perf_counter()
        try:
            y = np.asarray(base.sample_pre(size, rng), dtype=float)
            if y.shape != (size, base.dimension) or not np.isfinite(y).all():
                raise FloatingPointError("预提议生成返回了非有限几何或错误维度，不能当成普通几何拒绝")
            parts[stage_name] = time.perf_counter()-stage_start
            stage_name, stage_start = "random_seconds", time.perf_counter()
            uniform = open_uniform(rng, size)
            parts[stage_name] = time.perf_counter()-stage_start
            stage_name, stage_start = "screening_seconds", time.perf_counter()
            mask_attempted = True
            valid = np.asarray(base.domain.valid(y), bool)
            regions = np.asarray(base.domain.region(y), int)
            if valid.shape != (size,) or regions.shape != (size,) or not np.isin(regions[valid], (0, 1)).all():
                raise ValueError("几何筛选或区域标记返回了错误形状/标签")
            selected = np.flatnonzero(valid & (regions == region))
            parts[stage_name] = time.perf_counter()-stage_start
        except Exception as error:
            parts[stage_name] = time.perf_counter()-stage_start
            for i in active:
                failure = {"kind": "shared_sampler_error", "stage": stage_name,
                           "exception": type(error).__name__, "message": str(error),
                           "requested_proposal_ids": proposal_ids.copy(), "y": None if y is None else y.copy()}
                failures[i] = failure
                counters[i]["pre_proposals"] += size
                counters[i]["mask_evaluations"] += size if mask_attempted else 0
                counters[i]["proposal_trace"].append({
                    "start_id": int(proposal_ids[0]), "pre_proposals": size, "accepted_ids": [],
                    "feature_evaluations": 0, "extra_accepted": 0, **parts,
                    "feature_seconds": 0., "feature_actual_seconds": 0., "requested_source_seconds": 0.,
                    "executed_source_seconds": 0., "accept_seconds": 0., "active_methods": active,
                    "status": "failed", "failure_kind": "shared_sampler_error",
                    "proposals_returned": 0 if y is None else len(y)})
            draws += size
            break
        for i in active:
            counter = counters[i]
            counter["pre_proposals"] += size
            counter["mask_evaluations"] += size
            counter["illegal_rejections"] += int((~valid).sum())
            counter["other_region_rejections"] += int((valid & (regions != region)).sum())
            counter["feature_evaluations"] += len(selected)
            trace = {"start_id": int(proposal_ids[0]), "pre_proposals": size, "accepted_ids": [],
                     "feature_evaluations": len(selected), "extra_accepted": 0, **parts,
                     "accept_seconds": 0., "active_methods": active, "status": "complete"}
            previous_report = getattr(functions[i], "last_cost", None)
            feature_start = time.perf_counter()
            try:
                phi = evaluate_features(functions[i], y[selected], len(alphas[i]))
                feature_time = time.perf_counter()-feature_start
                trace.update(_feature_cost(functions[i], feature_time, len(alphas[i]), len(selected)))
            except Exception as error:
                actual = time.perf_counter()-feature_start
                trace.update(_failure_cost(functions[i], actual, len(alphas[i]), len(selected), previous_report))
                trace.update(status="failed", failure_kind="feature_error", failed_proposal_ids=proposal_ids[selected].tolist())
                failures[i] = {"kind": "feature_error", "exception": type(error).__name__, "message": str(error),
                               "proposal_ids": proposal_ids[selected].copy(), "y": y[selected].copy(),
                               "features_imputed": False}
                counter["feature_failures"] += 1
                counter["failed_feature_points"] += len(selected)
                counter["proposal_trace"].append(trace)
                continue
            accept_start = time.perf_counter()
            accepted = np.log(uniform[selected]) < -phi @ alphas[i]-norms[i]
            chosen = selected[accepted]
            take = min(targets[i]-count[i], len(chosen))
            data[i].append(y[chosen[:take]])
            identifiers[i].append(proposal_ids[chosen[:take]])
            count[i] += take
            counter["tilt_rejections"] += int((~accepted).sum())
            counter["accepted"] += take
            counter["extra_accepted"] += len(chosen)-take
            trace.update(accepted_ids=proposal_ids[chosen[:take]].tolist(), extra_accepted=len(chosen)-take,
                         accept_seconds=time.perf_counter()-accept_start)
            counter["proposal_trace"].append(trace)
        draws += size
    elapsed = time.perf_counter()-started
    result = []
    for i in range(len(targets)):
        counter = counters[i]
        status = ("not_requested" if targets[i] == 0 else "complete" if count[i] == targets[i]
                  else "exhausted" if failures[i] and failures[i]["kind"] == "proposal_cap" else "failed")
        counter.update(status=status, requested=int(targets[i]), shared_wall_seconds=elapsed,
                       max_proposals=max_proposals, exact_rejection_without_cap=max_proposals is None)
        counter["sampling_seconds"] = sum(t["base_map_seconds"]+t["random_seconds"]+t["screening_seconds"]+t["accept_seconds"]
                                            for t in counter["proposal_trace"])
        counter["feature_wall_seconds"] = sum(t["feature_actual_seconds"] for t in counter["proposal_trace"])
        counter["feature_charged_seconds"] = sum(t["feature_seconds"] for t in counter["proposal_trace"])
        counter["wall_seconds"] = counter["sampling_seconds"]+counter["feature_charged_seconds"]
        counter["wall_seconds_scope"] = "serial stage sum; shared stages fully charged to each active method"
        result.append(SampleBatch(np.concatenate(data[i]) if data[i] else np.empty((0, base.dimension)),
                                  np.concatenate(identifiers[i]) if identifiers[i] else np.empty(0, dtype=np.int64),
                                  counter, region, stream_id, status, int(targets[i]), failures[i]))
    return tuple(result)


def regional_sample(base, features_fn, alpha, region, n, rng, max_proposals=None,
                    chunk_size=1024, start_id=0, stream_id=""):
    if n < 1:
        raise ValueError("单区域采样目标必须为正")
    batch, = _sample_streams(base, [features_fn], [alpha], [n], region, rng, max_proposals=max_proposals,
                             chunk_size=chunk_size, start_id=start_id, stream_id=stream_id)
    batch.counters["actual_wall_seconds"] = batch.counters.pop("shared_wall_seconds")
    if batch.status == "exhausted":
        raise SamplingExhausted("区域拒绝采样达到显式预算，保留实际前缀与费用", batch)
    if batch.status == "failed":
        raise SamplerFailed("区域采样数值失败，保留原几何及已完成前缀，不填补特征或权重", batch)
    return batch


def coupled_regional_sample(base, features_a, alpha_a, n_a, features_b, alpha_b, n_b, region, rng,
                            max_proposals=None, chunk_size=1024, start_id=0, stream_id=""):


    result = _sample_streams(base, [features_a, features_b], [alpha_a, alpha_b], [n_a, n_b], region, rng,
                             max_proposals=max_proposals, chunk_size=chunk_size, start_id=start_id, stream_id=stream_id)
    if any(batch.status == "failed" for batch in result):
        raise SamplerFailed("至少一个耦合方法数值失败；另一方法及已完成前缀已完整保留", result)
    if any(batch.status == "exhausted" for batch in result):
        raise SamplingExhausted("显式proposal预算耗尽；各方法已完成前缀与费用保留", result)
    return result


def prefix_sampling_cost(batch, n):

    if not 1 <= n <= len(batch.y):
        raise ValueError("费用前缀必须对应实际已取得的接受点")
    last_id = int(batch.ids[n - 1])
    trace = [t for t in batch.counters.get("proposal_trace", []) if t["start_id"] <= last_id]
    if not trace or not any(last_id in t["accepted_ids"] for t in trace):
        raise ValueError("缺少该前缀的proposal trace，不能按平均接受率编造费用")
    stages = ("base_map_seconds", "random_seconds", "screening_seconds", "feature_seconds", "accept_seconds")
    result = {key: sum(t[key] for t in trace) for key in stages}
    result.update({"pre_proposals": sum(t["pre_proposals"] for t in trace),
                   "feature_evaluations": sum(t["feature_evaluations"] for t in trace),
                   "last_accepted_id": last_id, "accepted_prefix": n,
                   "wall_seconds": sum(result.values()),
                   "sampling_seconds": sum(result[k] for k in stages if k != "feature_seconds")})
    result.update({key: sum(t.get(key, 0.) for t in trace)
                   for key in ("feature_actual_seconds", "requested_source_seconds", "executed_source_seconds")})
    return result


def quota_prefix(n, k):
    if n < 8 or n % 8 or not 1 <= k <= 7 or not isinstance(k, (int, np.integer)):
        raise ValueError("生产前缀须为8的正倍数，k须为1到7的整数")
    return np.tile(np.r_[np.zeros(k, dtype=int), np.ones(8 - k, dtype=int)], n // 8)


def interleave_strata(closed, opened, k, n=None):
    n = len(closed) + len(opened) if n is None else n
    order = quota_prefix(n, k)
    if len(closed) < np.sum(order == 0) or len(opened) < np.sum(order == 1):
        raise ValueError("每个区域都必须实际取得冻结配额的样本，不能补零或重采旧库")
    result = np.empty((n,) + np.asarray(closed).shape[1:], dtype=np.asarray(closed).dtype)
    result[order == 0] = closed[:np.sum(order == 0)]
    result[order == 1] = opened[:np.sum(order == 1)]
    return result
