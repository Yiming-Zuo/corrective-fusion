from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from types import SimpleNamespace
import time

import mpmath as mp
import numpy as np
from scipy.special import logsumexp

from .runtime import RunError, atomic_json, atomic_npz, json_value, random_stream
from .sampling import DefensiveReference, ReferenceState
from .sampling.reference import _mass_info
from .physical.reference import (
    RegionalLaw, finite_sample_functionals, fit_control_coefficients,
    reference_integrands,
)
from .physical.statistics import Interval, bounded_mean_interval, _IV_LOCK
from .physical.inference import stratified_risk, stratified_free_energy_risk


@dataclass
class _State:
    identifier: str
    candidate: object
    features: object
    masses: np.ndarray
    bounds: np.ndarray
    constant_record: object

    @property
    def alpha(self):
        return np.asarray(self.candidate.alpha, dtype=float)


def _states(records):
    result = []
    for i, record in enumerate(records):
        if isinstance(record, dict):
            identifier = str(record["id"])
            candidate, features, constant = record["candidate"], record["features_fn"], record["constant"]
        else:
            candidate, features, constant = record
            identifier = f"state-{i}/{candidate.name}"
        point, bounds = _mass_info(constant)
        if point.shape != (2,) or bounds.shape != (2, 2):
            raise ValueError("参考状态必须有两个区域常数")
        result.append(_State(identifier, candidate, features, point, bounds, constant))
    if len({s.identifier for s in result}) != len(result):
        raise ValueError("共同参考中的状态ID必须唯一")
    return result


def _candidate_record(state):
    candidate = state.candidate.to_dict() if hasattr(state.candidate, "to_dict") else vars(state.candidate)
    function = state.features
    dictionary = getattr(function, "dictionary", None)
    return {"id": state.identifier, "candidate": candidate, "constants": state.constant_record,
            "dictionary": dictionary.to_dict() if dictionary is not None else None}


def _sum_mass(value):
    point, bounds = _mass_info(value)
    if point.shape == (2,):
        summed = bounds.sum(axis=0)
        summed = [float(np.nextafter(summed[0], -np.inf)), float(np.nextafter(summed[1], np.inf))]
        return {"estimate": float(point.sum()), "bounds": summed,
                "regional": json_value(value), "shared_unknown": "A_C(0)+A_O(0)"}
    if point.ndim != 0:
        raise ValueError("合法质量需要标量或两个区域质量")
    return {"estimate": float(point), "bounds": bounds.tolist(), "shared_unknown": "A_Omega"}


def _mass_bank(base, queries, out, settings, seed, molecule_code, progress):

    name = "base_mass"
    result_path = out / f"{name}.json"
    if result_path.exists():
        return json.loads(result_path.read_text(encoding="utf-8"))
    n = int(settings.get("reference_constant_points", settings.get("bank_prefixes", [2**18])[0]))
    chunk_size = int(settings.get("reference_chunk_size", 1024))
    rng = random_stream(seed, molecule_code, 0, "reference_cheap", batch=9002)
    residuals = []
    for start in range(0, n, chunk_size):
        count = min(chunk_size, n - start)
        path = out / name / f"chunk-{start:09d}.npz"
        if path.exists():
            with np.load(path, allow_pickle=False) as saved:
                residuals.append(saved["residual"])
                rng.bit_generator.state = json.loads(str(saved["rng_after"].item()))
            continue
        progress(f"reference-{name} {start + count}/{n}")
        tick = time.perf_counter()
        y = base.sample_pre(count, rng)
        valid = np.asarray(base.domain.valid(y), bool)
        residual = valid.astype(float)
        sampling_seconds = time.perf_counter() - tick
        atomic_npz(path, y=y, valid=valid, residual=residual,
                   rng_after=np.asarray(json.dumps(rng.bit_generator.state)))
        queries.ledger.record(f"reference/{name}", "reference_constant_sampling", sampling_seconds,
                              details={"points": count, "wide": False, "chunk": start, "queries_hf": 0})
        residuals.append(residual)
    residual = np.concatenate(residuals)
    allocation = float(settings.get("inference", {}).get("constant_delta", 1/360)) / 8
    interval = bounded_mean_interval(residual, 0., 1., allocation)
    low = float(np.nextafter(interval.low, -np.inf))
    high = float(np.nextafter(interval.high, np.inf))
    estimate = float(residual.mean())
    result = {"estimate": estimate, "bounds": [max(0., low), min(1., high)],
              "status": interval.status if estimate > 0 and low > 0 else "nonpositive_mass_lower_bound",
              "points": n, "known_control_mass": "0", "stream": name,
              "delta": allocation, "purpose": "independent_geometric_mass_no_hf"}
    if estimate <= 0:
        raise RunError("reference_mass_unresolved", f"{name}点质量非正，不能伪造参考密度")
    atomic_json(result_path, result)
    return result


def _density_arrays(base, data, adopted, all_states, base_mass, which="point"):
    region = data["region"].astype(int)
    index = {s.identifier: j for j, s in enumerate(all_states)}
    if which == "point":
        base_value = base_mass["estimate"]
        masses = [s.masses for s in all_states]
    else:

        endpoint = 1 if which == "lower" else 0
        base_value = base_mass["bounds"][endpoint]
        masses = [s.bounds[:, endpoint] for s in all_states]
    if min(base_value, *(float(np.min(x)) for x in masses)) <= 0:
        raise RunError("reference_constant_set_unresolved", "联合质量集合含零，无法形成有限参考密度外包")
    if which != "point":
        q_values = np.empty((len(region), len(all_states)))
        r_values = np.empty(len(region))
        with _IV_LOCK:
            previous = mp.iv.prec
            try:
                mp.iv.prec = 128
                for row, R in enumerate(region):
                    pre = mp.iv.mpf(float(data["log_pre"][row]))
                    q = [pre-mp.iv.mpf(float(data["tilt"][row, j]))-mp.iv.log(mp.iv.mpf(float(masses[j][R])))
                         for j in range(len(all_states))]
                    mixture = mp.iv.mpf(.75)*mp.iv.exp(pre)/mp.iv.mpf(float(base_value))
                    for state in adopted:
                        j = index[state.identifier]
                        numerator = state.candidate.k if R == 0 else 8-state.candidate.k
                        mixture += mp.iv.mpf(.25)*mp.iv.mpf(numerator)/8/len(adopted)*mp.iv.exp(q[j])
                    log_mix = _iv_interval(mp.iv.log(mixture))
                    r_values[row] = log_mix.low if which == "lower" else log_mix.high
                    for j, value in enumerate(q):
                        interval = _iv_interval(value)
                        q_values[row, j] = interval.low if which == "lower" else interval.high
            finally:
                mp.iv.prec = previous
        return r_values, q_values
    log_q = np.column_stack([data["log_pre"] - data["tilt"][:, j] - np.log(mass[region])
                            for j, mass in enumerate(masses)])
    terms = [math.log(.75) + data["log_pre"] - math.log(base_value)]
    for state in adopted:
        j = index[state.identifier]
        quota = state.candidate.k / 8
        proportions = np.where(region == 0, quota, 1 - quota)
        terms.append(np.log(.25 * proportions / len(adopted)) + log_q[:, j])
    return logsumexp(np.stack(terms), axis=0), log_q


def _raw_integrands(base, data, states, adopted, base_mass, log_f_key, which="point", density=None):
    log_r, log_q = density if density is not None else _density_arrays(base, data, adopted, states, base_mass, which)
    if which != "point":
        values = np.zeros((len(log_r), 2 + 2*len(states)))
        labels = ["I/0", "I/1"] + [f"K/{s.identifier}/{R}" for s in states for R in (0, 1)]
        with _IV_LOCK:
            previous = mp.iv.prec
            try:
                mp.iv.prec = 128
                for row, R in enumerate(data["region"]):
                    logf, logr = mp.iv.mpf(float(data[log_f_key][row])), mp.iv.mpf(float(log_r[row]))
                    integral = _iv_interval(mp.iv.exp(logf-logr))
                    values[row, R] = max(0., integral.low) if which == "upper" else integral.high
                    for j in range(len(states)):
                        value = _iv_interval(mp.iv.exp(2*logf-mp.iv.mpf(float(log_q[row, j]))-logr))
                        values[row, 2+2*j+R] = max(0., value.low) if which == "upper" else value.high
            finally:
                mp.iv.prec = previous
        return values, labels
    conditional = {}
    for j, state in enumerate(states):
        matrix = np.full((len(log_r), 2), -np.inf)
        matrix[np.arange(len(log_r)), data["region"]] = log_q[:, j]
        conditional[state.identifier] = matrix
    values, labels = reference_integrands(data[log_f_key], log_r, data["region"], conditional)
    return values, labels


def _chunk_queries(base, mixture, states, queries, directory, count, role, rng, *, hf_count,
                   chunk_size, max_proposals, progress, control_mode="cv"):
    if control_mode not in ("off", "pilot_fallback", "cv", "pilot_strict"):
        raise ValueError("未知参考控制失败策略")
    chunks = []
    control_failure = directory / "control_failure.json"
    if control_mode == "pilot_strict" and control_failure.exists():
        raise RunError("reference_control_failed", "严格模式的已记录控制失败须先处理，不能在恢复时自动切换参考模式")
    for start in range(0, count, chunk_size):
        size = min(chunk_size, count - start)
        path = directory / f"chunk-{start:09d}.npz"
        meta_path = path.with_suffix(".json")
        if path.exists():
            with np.load(path, allow_pickle=False) as saved:
                data = {key: saved[key] for key in saved.files}
            rng.bit_generator.state = json.loads(str(data["rng_after"].item()))
            meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {"role": role, "start": start}
            if len(data["y"]) != size:
                raise RunError("reference_chunk_changed", "恢复参考时chunk大小已改变")
        else:
            progress(f"{role} sampling {start + size}/{count}")
            sample = mixture.sample(size, rng, max_proposals=max_proposals,
                                    chunk_size=min(1024, max(128, size)), stream_id=f"{role}/{start}")
            data = {"y": sample.y, "sample_index": np.arange(start, start + size),
                    "proposal_ids": sample.ids, "rng_after": np.asarray(json.dumps(rng.bit_generator.state))}

            atomic_npz(path, **data)
            event = queries.ledger.record(role, "reference_sampling", sample.counters["wall_seconds"],
                                          details={"chunk": start, "points": size, **sample.counters})
            meta = {"role": role, "start": start, "sampling": sample.counters, "sampling_event": event}
            atomic_json(meta_path, meta)
        y = data["y"]
        if "source_u" not in data:
            source = queries.source_query(y, role=f"{role}/source")
            data["source_u"] = np.column_stack([source[i] for i in range(4)])
            data["region"] = np.asarray(base.domain.region(y), dtype=int)
            data["log_pre"] = base.log_pre(y)
            data["log_jacobian"] = base.domain.log_jacobian(y)
            atomic_npz(path, **data)
        if "tilt" not in data:
            columns = []
            for state in states:
                function = state.features
                if len(state.alpha) == 0:
                    columns.append(np.zeros(size))
                    continue
                if hasattr(function, "dictionary") and hasattr(state.candidate, "features_partial"):
                    source = {i: data["source_u"][:, i] for i in range(4)}
                    phi = state.candidate.features_partial(function.dictionary, y, source,
                        data["log_pre"], data["log_jacobian"], data["region"])
                else:
                    phi = np.asarray(function(y), float)
                if not np.isfinite(phi).all() or np.any(np.abs(phi) > 1 + 1e-12):
                    raise RunError("reference_feature_invalid", "参考点的冻结特征无效")
                columns.append(phi @ state.alpha)
            data["tilt"] = np.column_stack(columns)
            atomic_npz(path, **data)
        if control_mode != "off" and not control_failure.exists() and "control_kcal_mol" not in data:
            try:
                values, log_f, report = queries.control_values(y, role=f"{role}/control")
                data["control_kcal_mol"], data["control_log_f"] = values, log_f
                meta["control"] = report
                atomic_npz(path, **data)
                atomic_json(meta_path, meta)
            except Exception as error:
                failure = {"role": role, "chunk": start, "chunk_size": size, "exception": type(error).__name__, "reason": str(error),
                           "failed_control_not_imputed": True, "hf_samples_unchanged": True,
                           "rule": "freeze_importance_before_main_reference" if control_mode == "pilot_fallback"
                                   else "complete_fixed_hf_direct_diagnostic_cv_unresolved"}
                atomic_json(control_failure, failure)
                meta["control_failure"] = failure
                atomic_json(meta_path, meta)
                if control_mode == "pilot_strict":
                    raise
        local_hf = max(0, min(size, hf_count - start))
        existing_hf = len(data["hf_kcal_mol"]) if "hf_kcal_mol" in data else 0
        if existing_hf > size:
            raise RunError("reference_chunk_corrupted", "已保存HF点数超出chunk长度")
        if local_hf > existing_hf:
            progress(f"{role} HF {start + local_hf}/{hf_count}")
            values, log_f, report = queries.hf_values(y[existing_hf:local_hf], role=f"{role}/hf")
            if existing_hf:
                data["hf_kcal_mol"] = np.concatenate([data["hf_kcal_mol"], values])
                data["hf_log_f"] = np.concatenate([data["hf_log_f"], log_f])
                meta["hf_extensions"] = [*meta.get("hf_extensions", []), report]
            else:
                data["hf_kcal_mol"], data["hf_log_f"] = values, log_f
                meta["hf"] = report
            atomic_npz(path, **data)
            atomic_json(meta_path, meta)
        chunks.append(path)
        if control_mode == "cv" and control_failure.exists():
            failure = json.loads(control_failure.read_text(encoding="utf-8"))
            stop = max(hf_count, failure["chunk"]+failure["chunk_size"])
            if start+size >= stop:
                break
    return chunks


def _load_chunks(paths, *, hf_only=False, max_rows=None):
    blocks = []
    for path in paths:
        with np.load(path, allow_pickle=False) as saved:
            rows = len(saved["hf_log_f"]) if hf_only and "hf_log_f" in saved else (0 if hf_only else len(saved["y"]))
            if rows == 0:
                continue
            keys = ("y", "source_u", "region", "log_pre", "log_jacobian", "tilt")
            block = {key: saved[key][:rows] for key in keys}
            if "control_log_f" in saved:
                block["control_log_f"] = saved["control_log_f"][:rows]
            if hf_only:
                block["hf_log_f"] = saved["hf_log_f"]
            blocks.append(block)
    if not blocks:
        raise RunError("reference_empty", "参考数据为空")
    common = set.intersection(*(set(block) for block in blocks))
    combined = {key: np.concatenate([block[key] for block in blocks]) for key in common}
    if max_rows is not None:
        total = len(combined["y"])
        if hf_only and total < max_rows:
            raise RunError("reference_prefix_incomplete", f"已保存HF样本不足预定前缀：{total} < {max_rows}")
        limit = min(total, int(max_rows))
        combined = {key: value[:limit] for key, value in combined.items()}
    return combined


def _outer_mean(lower_values, upper_values, certified_range, delta):

    low, high = map(float, certified_range)
    lower_values, upper_values = np.asarray(lower_values), np.asarray(upper_values)
    if np.any(lower_values > upper_values) or np.any(lower_values > high) or np.any(upper_values < low):
        raise RunError("reference_range_contradicted", "参考原始观测外包与范围证书不相交")

    left = np.maximum(lower_values, low)
    right = np.minimum(upper_values, high)
    lci = bounded_mean_interval(left, low, high, delta / 2, sides="lower")
    uci = bounded_mean_interval(right, low, high, delta / 2, sides="upper")
    status = "ok" if lci.status == uci.status == "ok" else "numerically_unresolved_outer_bound"
    return Interval(lci.low, uci.high, status)


def _control_interval(g_low, g_high, h_low, h_high, b, g_range, h_range, allocation):
    direct = _outer_mean(g_low, g_high, g_range, allocation)
    if h_low is None:
        return direct
    n, M = len(g_low), len(h_low)
    if b == 0 or M == n:
        return direct
    c = b * (1 - n / M)
    first_low = g_low - np.maximum(c * h_low[:n], c * h_high[:n])
    first_high = g_high - np.minimum(c * h_low[:n], c * h_high[:n])
    first_range = (g_range[0] - max(c * h_range[0], c * h_range[1]),
                   g_range[1] - min(c * h_range[0], c * h_range[1]))
    second_low = np.minimum(c * h_low[n:], c * h_high[n:])
    second_high = np.maximum(c * h_low[n:], c * h_high[n:])
    second_range = sorted((c * h_range[0], c * h_range[1]))
    first = _outer_mean(first_low, first_high, first_range, allocation)
    second = _outer_mean(second_low, second_high, second_range, allocation)
    lower, upper = max(direct.low, first.low + second.low), min(direct.high, first.high + second.high)
    if lower > upper:
        return Interval(direct.low, direct.high, "incompatible_reference_set")
    return Interval(float(np.nextafter(lower, -np.inf)), float(np.nextafter(upper, np.inf)),
                    "ok" if first.status == second.status == direct.status == "ok" else "unresolved")


def _read_ranges(settings, states, queries, *, use_control=True):
    value = settings.get("reference_ranges")
    if value is None:
        return None
    if isinstance(value, (str, Path)):
        value = json.loads(Path(value).read_text(encoding="utf-8"))
    if not value.get("certificate_id") or not value.get("provenance"):
        raise ValueError("参考范围需提供有效来源，不能使用本批样本极差")
    value = json.loads(json.dumps(value))
    if value.get("absolute_energy_zero"):
        if "log_v_bounds" not in value or (use_control and "control_log_v_bounds" not in value) or "g" in value or "h" in value:
            raise ValueError("绝对能量零点证书仅接受HF/control的log_v范围；原始g/h范围须显式完成对应指数换算")
        with _IV_LOCK:
            old = mp.iv.prec
            try:
                mp.iv.prec = 128
                for field, anchor_name in (("log_v_bounds", "hf_kcal_mol"),
                                           ("control_log_v_bounds", "control_kcal_mol")):
                    if not use_control and field == "control_log_v_bounds":
                        continue
                    value["absolute_"+field] = value[field]
                    shift = mp.iv.mpf(float(queries.anchor[anchor_name])) / mp.iv.mpf(float(queries.rt))
                    translated = []
                    for lower, upper in value[field]:
                        result = _iv_interval(mp.iv.mpf([float(lower), float(upper)]) + shift)
                        translated.append([result.low, result.high])
                    value[field] = translated
            finally:
                mp.iv.prec = old
        value["energy_anchor_kcal_mol"] = queries.anchor["hf_kcal_mol"]
        if use_control:
            value["control_energy_anchor_kcal_mol"] = queries.anchor["control_kcal_mol"]
        value["anchor_translation"] = "仅代数加上冻结anchor/RT；未使用参考结果拟合或改变原始范围"
    if "g" in value and ("h" in value or not use_control):
        return value
    if "log_v_bounds" in value and ("control_log_v_bounds" in value or not use_control):
        raw, cheap = [], []
        with _IV_LOCK:
            old = mp.iv.prec
            try:
                mp.iv.prec = 128
                factor = mp.iv.mpf(4) / mp.iv.mpf(3)
                for key, target in (("log_v_bounds", raw), ("control_log_v_bounds", cheap)):
                    if not use_control and key == "control_log_v_bounds":
                        continue
                    bounds = np.asarray(value[key], dtype=float)
                    if bounds.shape != (2, 2) or not np.isfinite(bounds).all():
                        raise ValueError("参考log(f/q_pre)范围需要两区域的有限上下界")
                    for R in (0, 1):
                        upper = factor * mp.iv.exp(mp.iv.mpf(float(bounds[R, 1])))
                        target.append([0.0, float(np.nextafter(float(upper.b), np.inf))])
                    for state in states:
                        norm = sum((abs(mp.iv.mpf(float(x))) for x in state.alpha), mp.iv.mpf(0))
                        for R in (0, 1):
                            upper = factor * mp.iv.exp(2 * norm + 2 * mp.iv.mpf(float(bounds[R, 1])))
                            target.append([0.0, float(np.nextafter(float(upper.b), np.inf))])
            finally:
                mp.iv.prec = old
        return {**value, "g": raw, "h": cheap}
    raise ValueError("参考范围需g/h原始积分范围，或HF与control的log(f/q_pre)范围")


def _point_control(g, h, b):
    if h is None:
        return float(g.mean()), float(np.var(g, ddof=1)/len(g))
    n, M = len(g), len(h)
    estimate = float(g.mean() + b * (h.mean() - h[:n].mean()))
    first = g - b * (1 - n / M) * h[:n]
    variance = float(np.var(first, ddof=1) / n)
    if M > n:
        variance += float((b * (1 - n / M)) ** 2 * np.var(h[n:], ddof=1) / (M - n))
    return estimate, variance


def _endpoint_record(state, settings):
    counts = [int(settings.get("production", 512))]
    if state.candidate.n_star is not None:
        counts.append(int(state.candidate.n_star))
    if any(n % 8 or n < 8 for n in counts):
        raise ValueError("有限样本前缀需要冻结的正配额菜单")
    return sorted(set(counts))


def _validate_laplace_settings(settings):
    count = settings.get("reference_laplace_node_count", 64)
    low = float(settings.get("reference_laplace_min", 1e-5))
    high = float(settings.get("reference_laplace_max", 1e3))
    if isinstance(count, bool) or not isinstance(count, (int, np.integer)) or count < 4:
        raise ValueError("Laplace求积至少需四个冻结节点，数量必须为整数")
    if not np.isfinite([low, high]).all() or not 0 < low < high:
        raise ValueError("Laplace节点端点须正、有限且严格递增")
    return int(count), low, high


def _freeze_laplace(pilot_g, settings, states):
    mean_integrals = pilot_g[:, :2].mean(axis=0)

    scales = np.where(mean_integrals > 0, mean_integrals, 1.0)
    node_count, low, high = _validate_laplace_settings(settings)
    if not np.isfinite(scales).all():
        raise FloatingPointError("Laplace先导积分尺度不可表示")
    scaled = np.geomspace(low, high, node_count)
    with np.errstate(over="ignore", under="ignore"):
        total_scale = scales.sum()
        mse_nodes = scaled/total_scale if np.isfinite(total_scale) else np.exp(np.log(scaled)-logsumexp(np.log(scales)))
    if not np.isfinite(mse_nodes).all() or np.any(mse_nodes <= 0) or np.any(np.diff(mse_nodes) <= 0):
        raise FloatingPointError("Laplace先导尺度产生不可表示或非递增节点")
    return {"mse_nodes": mse_nodes.tolist(), "log_nodes": scaled.tolist(),
            "regional_scales": scales.tolist(), "scale_source": "independent_pilot_partition_means",
            "pilot_missing_region": (mean_integrals <= 0).tolist(),
            "endpoints": {s.identifier: _endpoint_record(s, settings) for s in states},
            "frozen_before_reference": True}


def _kernel_specifications(states, frozen):
    specs = []
    for state in states:
        for n in frozen["endpoints"][state.identifier]:
            for R in (0, 1):
                n_region = n * (state.candidate.k if R == 0 else 8 - state.candidate.k) // 8
                for kind, orders in (("mse", (0, 1, 2, 3)), ("log", (0, 1))):
                    scale = 1.0 if kind == "mse" else frozen["regional_scales"][R]
                    for node_index, t in enumerate(frozen[f"{kind}_nodes"]):
                        for order in orders:
                            specs.append({"state": state.identifier, "n": n, "region": R,
                                          "n_region": n_region, "kind": kind, "scale": scale,
                                          "node_index": node_index, "t": t, "order": order})
    return specs


def _component_budget(settings, adopted_count, diagnostic_count, frozen, actual_components):
    groups = settings.get("groups")
    planned_adopted = max(adopted_count, 2*int(groups)) if groups is not None else adopted_count
    variants = settings.get("ablation_variants", [])
    planned_diagnostics = max(diagnostic_count, (len(variants)+3)*int(groups)) if groups is not None and variants else diagnostic_count
    raw = 2+2*(planned_adopted+planned_diagnostics)
    kernels = planned_adopted*2*2*(4*len(frozen["mse_nodes"])+2*len(frozen["log_nodes"]))
    global_upper = 4*(raw+kernels)
    total = int(settings.get("reference_total_components", global_upper))
    if total < max(actual_components, global_upper):
        raise ValueError("reference_total_components不得小于冻结四例全部诊断槽和双endpoint节点的全局上界")
    return total, global_upper


def _kernel(data, log_r, log_q, state_index, state, spec, energy_key, *, density_lower=None, density_upper=None):
    R, k = spec["region"], spec["order"]
    rows = data["region"] == R
    log_v = np.log(state.masses[R]) + data[energy_key][rows] - data["log_pre"][rows] + data["tilt"][rows, state_index]
    s = spec["t"] / (spec["n_region"] * spec["scale"])
    maximum_log = np.log(np.finfo(float).max)
    exponent = np.full(len(log_v), -np.inf)
    finite_exp = log_v + np.log(s) < maximum_log
    exponent[finite_exp] = k * log_v[finite_exp] - np.exp(log_v[finite_exp] + np.log(s))
    ratio = log_q[rows, state_index] - log_r[rows]
    output = np.zeros(len(data["region"]))
    output[rows] = np.exp(ratio + exponent)
    if density_lower is None:
        return output
    rl, ql = density_lower
    ru, qu = density_upper
    low, high = np.zeros_like(output), np.zeros_like(output)
    with _IV_LOCK:
        previous = mp.iv.prec
        try:
            mp.iv.prec = 128
            argument = mp.iv.mpf(float(spec["t"])) / (spec["n_region"] * mp.iv.mpf(float(spec["scale"])))
            mass_log = mp.iv.log(mp.iv.mpf(float(state.masses[R])))
            for row in np.flatnonzero(rows):
                lv = mass_log + mp.iv.mpf(float(data[energy_key][row])) - mp.iv.mpf(float(data["log_pre"][row])) + mp.iv.mpf(float(data["tilt"][row, state_index]))
                kernel_log = k*lv - argument*mp.iv.exp(lv)
                lower = mp.iv.exp(mp.iv.mpf(float(ql[row, state_index]))-mp.iv.mpf(float(ru[row]))+kernel_log)
                upper = mp.iv.exp(mp.iv.mpf(float(qu[row, state_index]))-mp.iv.mpf(float(rl[row]))+kernel_log)
                low[row], high[row] = max(0., _iv_interval(lower).low), _iv_interval(upper).high
        finally:
            mp.iv.prec = previous
    return output, low, high


def _kernel_bound(spec, n_adopted, state, log_v_bounds=None):
    lam = (state.candidate.k if spec["region"] == 0 else 8 - state.candidate.k) / 8
    k = spec["order"]
    with _IV_LOCK:
        old = mp.iv.prec
        try:
            mp.iv.prec = 128
            cap = mp.iv.mpf(4 * n_adopted) / mp.iv.mpf(lam)
            s = mp.iv.mpf(float(spec["t"]))/(mp.iv.mpf(spec["n_region"])*mp.iv.mpf(float(spec["scale"])))
            if log_v_bounds is not None:
                radius = float(np.sum(np.abs(state.alpha)))
                bounds = log_v_bounds[spec["region"]]
                low = mp.iv.exp(mp.iv.log(mp.iv.mpf(float(state.masses[spec["region"]]))) + mp.iv.mpf(float(bounds[0]))-radius)
                high = mp.iv.exp(mp.iv.log(mp.iv.mpf(float(state.masses[spec["region"]]))) + mp.iv.mpf(float(bounds[1]))+radius)
                wlo, whi = max(0., _iv_interval(low).low), _iv_interval(high).high
                if wlo > 0 and np.isfinite(whi):
                    values = [mp.iv.mpf(wlo), mp.iv.mpf(whi)]
                    if k:
                        peak = mp.iv.mpf(k)/s
                        if peak.b >= wlo and peak.a <= whi:
                            values.append(peak)
                    maximum = max(float((cap*v**k*mp.iv.exp(-s*v)).b) for v in values)
                    return float(np.nextafter(maximum, np.inf))
            if k:
                cap *= (mp.iv.mpf(k) / (mp.iv.e * s)) ** k
            return float(np.nextafter(float(cap.b), np.inf))
        finally:
            mp.iv.prec = old


def _iv_interval(value):
    return Interval(float(np.nextafter(float(value.a), -np.inf)), float(np.nextafter(float(value.b), np.inf)))


def _population_image(iC, iO):
    lower = iC.a/(iC.a+iO.b)
    upper = iC.b/(iC.b+iO.a)
    return mp.iv.mpf([max(0., float(np.nextafter(float(lower.a), -np.inf))),
                      min(1., float(np.nextafter(float(upper.b), np.inf)))])


def _laplace_components(moments, n):
    a0, a1, a2, a3 = moments
    if a0.b < 0 or a0.a > 1 or any(a.b < 0 for a in moments[1:]):
        raise ValueError("incompatible_laplace_moments:与非负矩或a0≤1不相交")
    if a0.a < 0 or a0.b > 1:
        a0 = mp.iv.mpf([max(0., float(a0.a)), min(1., float(a0.b))])
    L = a0 ** n
    A = a0 ** (n - 1) * a1
    ni = mp.iv.mpf(n)
    B = a0 ** (n - 1) * a2 / ni
    C = a0 ** (n - 1) * a3 / ni**2
    if n >= 2:
        B += (ni - 1) / ni * a0 ** (n - 2) * a1**2
        C += 3 * (ni - 1) / ni**2 * a0 ** (n - 2) * a1 * a2
    if n >= 3:
        C += (ni - 1) * (ni - 2) / ni**2 * a0 ** (n - 3) * a1**3
    return L, A, B, C


def _convex_integral_over_t(nodes, values, derivatives):

    with _IV_LOCK:
        old = mp.iv.prec
        try:
            mp.iv.prec = 128
            lower, upper = mp.iv.mpf(0), mp.iv.mpf(0)
            for i, (af, bf) in enumerate(zip(nodes[:-1], nodes[1:])):
                a, b = mp.iv.mpf(float(af)), mp.iv.mpf(float(bf))
                f0, f1 = values[i], values[i+1]
                slope = (mp.iv.mpf(f1.high) - mp.iv.mpf(f0.high)) / (b - a)
                intercept = mp.iv.mpf(f0.high) - slope * a
                upper += slope * (b - a) + intercept * mp.iv.log(b / a)
                supports = []
                for x, f, d in ((a, f0.low, derivatives[i].low), (b, f1.low, derivatives[i+1].high)):
                    sl = mp.iv.mpf(d)
                    it = mp.iv.mpf(f) - sl*x
                    supports.append(sl*(b-a)+it*mp.iv.log(b/a))
                lower += mp.iv.mpf(max(0., *(float(np.nextafter(float(v.a), -np.inf)) for v in supports)))
            return _iv_interval(mp.iv.mpf([max(0., float(lower.a)), max(0., float(upper.b))]))
        finally:
            mp.iv.prec = old


def _expint_tail_bounds(x):

    x = mp.iv.mpf(float(x))
    return mp.iv.mpf([max(0., float(np.nextafter(float((mp.iv.exp(-x)/(x+1)).a), -np.inf))),
                      float(np.nextafter(float((mp.iv.exp(-x)/x).b), np.inf))])


def _log_moment_enclosure(nodes, L, derivative, support):
    if support is None or min(support) <= 0 or not np.isfinite(support).all():
        return Interval(-np.inf, np.inf, "missing_positive_weight_support")
    laplace = _convex_integral_over_t(nodes, L, derivative)
    with _IV_LOCK:
        old = mp.iv.prec
        try:
            mp.iv.prec = 128
            exp_values = [_iv_interval(mp.iv.exp(-mp.iv.mpf(float(t)))) for t in nodes]
        finally:
            mp.iv.prec = old
    exp_derivatives = [Interval(-v.high, -v.low) for v in exp_values]
    exponential = _convex_integral_over_t(nodes, exp_values, exp_derivatives)
    low = exponential.low - laplace.high
    high = exponential.high - laplace.low
    with _IV_LOCK:
        old = mp.iv.prec
        try:
            mp.iv.prec = 128
            eps, last = mp.iv.mpf(float(nodes[0])), float(nodes[-1])
            small = mp.iv.mpf([min(0., support[0]-1), max(0., support[1]-1)]) * eps
            basic = _expint_tail_bounds(last)
            tail = basic - mp.iv.mpf([float(_expint_tail_bounds(last*support[1]).a),
                                      float(_expint_tail_bounds(last*support[0]).b)])
            result = mp.iv.mpf([low, high]) + small + tail
            return _iv_interval(result)
        finally:
            mp.iv.prec = old


def _population_integral_enclosure(nodes, H, derivative, Lu, Lup, population):

    nodes = np.asarray(nodes, dtype=float)
    if len(nodes) < 2 or not np.isfinite(nodes).all() or np.any(nodes <= 0) or np.any(np.diff(nodes) <= 0):
        raise ValueError("Laplace积分节点须正、有限且严格递增")
    with _IV_LOCK:
        old = mp.iv.prec
        try:
            mp.iv.prec = 128
            low, high = mp.iv.mpf(0), mp.iv.mpf(0)
            for j, (af, bf) in enumerate(zip(nodes[:-1], nodes[1:])):
                a, b = mp.iv.mpf(float(af)), mp.iv.mpf(float(bf))
                slope = (mp.iv.mpf(H[j+1].high)-mp.iv.mpf(H[j].high))/(b-a)
                high += mp.iv.mpf(H[j].high)*(b*b-a*a)/2+slope*((b**3-a**3)/3-a*(b*b-a*a)/2)
                supports = []
                for x, f, d in ((a, H[j].low, derivative[j].low), (b, H[j+1].low, derivative[j+1].high)):
                    ss, ff = mp.iv.mpf(d), mp.iv.mpf(f)
                    supports.append(ff*(b*b-a*a)/2+ss*((b**3-a**3)/3-x*(b*b-a*a)/2))
                low += mp.iv.mpf(max(0., *(float(np.nextafter(float(v.a), -np.inf)) for v in supports)))
            p = mp.iv.mpf(float(population))
            M = max(float((p*p).b), float(((1-p)**2).b))
            first = 1-mp.iv.mpf(Lu[0].low)+mp.iv.mpf(float(nodes[0]))*mp.iv.mpf(Lup[0].high)
            last = mp.iv.mpf(Lu[-1].high)-mp.iv.mpf(float(nodes[-1]))*mp.iv.mpf(Lup[-1].low)
            if first.b < 0 or last.b < 0:
                raise ValueError("incompatible_laplace_end_remainder:联合矩的非负端部余项上界为负")
            high += mp.iv.mpf(M)*(mp.iv.mpf(max(0., float(first.b)))+mp.iv.mpf(max(0., float(last.b))))
            return Interval(max(0., float(np.nextafter(float(low.a), -np.inf))),
                            min(1., float(np.nextafter(float(high.b), np.inf))))
        finally:
            mp.iv.prec = old


def _auxiliary_bounds(states, all_states, frozen, specs, intervals, I_intervals, ranges, rt):
    if (intervals is None or I_intervals is None or min(i.low for i in I_intervals) <= 0
            or any(i.status != "ok" for i in I_intervals)):
        return {s.identifier: {str(n): {"population_mse": Interval(0., 1., "reference_set_unresolved"),
                "free_energy_bias": Interval(-np.inf, np.inf, "reference_set_unresolved"), "status": "unresolved"}
                for n in frozen["endpoints"][s.identifier]} for s in states}
    lookup = {(sp["state"], sp["n"], sp["region"], sp["kind"], sp["node_index"], sp["order"]): ci
              for sp, ci in zip(specs, intervals)}
    output = {}
    with _IV_LOCK:
        old = mp.iv.prec
        try:
            mp.iv.prec = 128
            I = [mp.iv.mpf([v.low, v.high]) for v in I_intervals]
            p = _population_image(I[0], I[1])
            for state in states:
                by_prefix = {}
                for n in frozen["endpoints"][state.identifier]:
                    relevant = [ci for spec, ci in zip(specs, intervals) if spec["state"] == state.identifier and spec["n"] == n]
                    relevant_specs = [spec for spec in specs if spec["state"] == state.identifier and spec["n"] == n]
                    flagged = sorted({ci.status for ci in relevant if ci.status != "ok"})
                    if flagged:
                        incompatible = any("incompatible" in status or "empty" in status for status in flagged)
                        code = "incompatible_laplace_set" if incompatible else "unresolved_laplace_set"
                        by_prefix[str(n)] = {"population_mse": Interval(0., 1., code),
                            "free_energy_bias": Interval(-np.inf, np.inf, code),
                            "status": "incompatible" if incompatible else "unresolved",
                            "reason": "原始核集合的状态不能在函数量变换时升级", "input_statuses": flagged}
                        continue
                    contradiction = any(ci.high < 0 or (spec["order"] == 0 and ci.low > 1)
                                        for spec, ci in zip(relevant_specs, relevant))
                    if contradiction:
                        by_prefix[str(n)] = {"population_mse": Interval(0., 1., "incompatible_laplace_set"),
                            "free_energy_bias": Interval(-np.inf, np.inf, "incompatible_laplace_set"),
                            "status": "incompatible", "reason": "Laplace原始矩集合与非负矩或a0≤1不相交"}
                        continue
                    H, Hp, Lu, Lup = [], [], [], []
                    contradiction = False
                    for j, _ in enumerate(frozen["mse_nodes"]):
                        regional = []
                        for R in (0, 1):
                            moments = [lookup[(state.identifier, n, R, "mse", j, k)] for k in range(4)]
                            moments = [mp.iv.mpf([max(0., v.low), v.high]) for v in moments]
                            nr = n * (state.candidate.k if R == 0 else 8-state.candidate.k) // 8
                            regional.append(_laplace_components(moments, nr))
                        lc, ac, bc, cc = regional[0]
                        lo, ao, bo, co = regional[1]
                        h = (1-p)**2*bc*lo+p*p*lc*bo-2*p*(1-p)*ac*ao
                        hp = -(1-p)**2*(cc*lo+bc*ao)-p*p*(ac*bo+lc*co)+2*p*(1-p)*(bc*ao+ac*bo)
                        hi = _iv_interval(h)
                        hpi = _iv_interval(hp)
                        if hi.high < 0 or hpi.low > 0:
                            contradiction = True
                            break
                        H.append(Interval(max(0., hi.low), max(0., hi.high)))
                        Hp.append(Interval(min(hpi.low, 0.), min(hpi.high, 0.)))
                        Lu.append(_iv_interval(lc*lo))
                        Lup.append(_iv_interval(-ac*lo-lc*ao))
                    if contradiction:
                        by_prefix[str(n)] = {"population_mse": Interval(0., 1., "incompatible_laplace_set"),
                            "free_energy_bias": Interval(-np.inf, np.inf, "incompatible_laplace_set"),
                            "status": "incompatible", "reason": "Laplace联合矩与H≥0或H'≤0不相交"}
                        continue
                    p_far = float(p.a) if abs(float(p.a)-.5) > abs(float(p.b)-.5) else float(p.b)
                    try:
                        mse = _population_integral_enclosure(frozen["mse_nodes"], H, Hp, Lu, Lup, p_far)
                    except ValueError as error:
                        if not str(error).startswith("incompatible_laplace"):
                            raise
                        by_prefix[str(n)] = {"population_mse": Interval(0., 1., "incompatible_laplace_set"),
                            "free_energy_bias": Interval(-np.inf, np.inf, "incompatible_laplace_set"),
                            "status": "incompatible", "reason": str(error)}
                        continue
                    mse = Interval(max(0., mse.low), min(1., mse.high), mse.status)
                    log_moments = []
                    for R in (0, 1):
                        nr = n * (state.candidate.k if R == 0 else 8-state.candidate.k) // 8
                        scale = frozen["regional_scales"][R]
                        vals, ders = [], []
                        for j, _ in enumerate(frozen["log_nodes"]):
                            a0, a1 = [lookup[(state.identifier, n, R, "log", j, k)] for k in (0, 1)]
                            a0 = mp.iv.mpf([max(0., a0.low), min(1., a0.high)])
                            a1 = mp.iv.mpf([max(0., a1.low), a1.high])
                            vals.append(_iv_interval(a0**nr))
                            ders.append(_iv_interval(-a0**(nr-1)*a1/scale))
                        support = None
                        if ranges and "log_v_bounds" in ranges:
                            raw_bound = ranges["log_v_bounds"][R]
                            radius = float(np.sum(np.abs(state.alpha)))
                            support = np.exp(np.log(state.masses[R]) + np.asarray(raw_bound) + [-radius, radius]) / scale
                        moment = _log_moment_enclosure(frozen["log_nodes"], vals, ders, support)
                        if np.isfinite([moment.low, moment.high]).all():
                            shift = mp.iv.log(I[R]/scale)
                            moment = _iv_interval(mp.iv.mpf([moment.low, moment.high])-shift)
                        log_moments.append(moment)
                    if all(np.isfinite([v.low, v.high]).all() for v in log_moments):
                        bias = _iv_interval(-mp.iv.mpf(rt)*(mp.iv.mpf([log_moments[0].low, log_moments[0].high])
                                                                           -mp.iv.mpf([log_moments[1].low, log_moments[1].high])))
                    else:
                        bias = Interval(-np.inf, np.inf, "missing_positive_weight_support")
                    by_prefix[str(n)] = {"population_mse": mse, "free_energy_bias": bias,
                                        "status": "ok" if np.isfinite([bias.low, bias.high]).all() else "unresolved"}
                output[state.identifier] = by_prefix
        finally:
            mp.iv.prec = old
    return output


def _range_identity_issues(ranges, base, queries, labels, *, use_control=True):
    if ranges is None:
        return ["missing_reference_range_certificate"]
    required = {"domain": getattr(base.domain, "record", None),
                "flow_artifact": base.flow.artifact_identity(),
                "target_identity": getattr(queries, "target_identity", None),
                "energy_anchor_kcal_mol": queries.anchor["hf_kcal_mol"]}
    if use_control:
        required["control_energy_anchor_kcal_mol"] = queries.anchor["control_kcal_mol"]
    issues = [f"reference_range_identity_mismatch:{key}" for key, value in required.items()
              if key not in ranges or json_value(ranges[key]) != json_value(value)]
    if required["target_identity"] is None:
        issues.append("reference_target_identity_missing")
    try:
        coverage_error = float(ranges.get("coverage_error", 0.))
    except (TypeError, ValueError):
        coverage_error = np.nan
    if not np.isfinite(coverage_error) or coverage_error != 0.:
        issues.append("unallocated_reference_range_coverage_error")
    if "log_v_bounds" not in ranges:
        if ranges.get("labels") != labels:
            issues.append("reference_range_identity_mismatch:labels")
        if json_value(ranges.get("reference_mixture")) != {"base": 0.75, "adopted": 0.25}:
            issues.append("reference_range_identity_mismatch:reference_mixture")
    return issues


def _reference_precision(estimates, raw_intervals, states, auxiliary, production, rt):
    if raw_intervals is None or min(ci.low for ci in raw_intervals[:2]) <= 0:
        return {"status": "unresolved", "fallback_passed": False, "reason": "reference_integral_set_unresolved"}
    with _IV_LOCK:
        old = mp.iv.prec
        try:
            mp.iv.prec = 128
            iC, iO = [mp.iv.mpf([ci.low, ci.high]) for ci in raw_intervals[:2]]
            p = _iv_interval(_population_image(iC, iO))
            f = _iv_interval(-mp.iv.mpf(rt)*mp.iv.log(iC/iO))
            risks, relative = {}, []
            for j, state in enumerate(states):
                kc, ko = [mp.iv.mpf([ci.low, ci.high]) for ci in raw_intervals[2+2*j:4+2*j]]
                vc, vo = kc-iC*iC, ko-iO*iO
                if vc.b < 0 or vo.b < 0:
                    return {"status": "incompatible", "fallback_passed": False,
                            "reason": "incompatible_reference_second_moment:K_R_upper<I_R_lower_squared",
                            "state": state.identifier, "population_interval": p, "free_energy_interval": f}
                vc = mp.iv.mpf([max(0., float(vc.a)), max(0., float(vc.b))])
                vo = mp.iv.mpf([max(0., float(vo.a)), max(0., float(vo.b))])
                lam = mp.iv.mpf(state.candidate.k)/8
                risk = _iv_interval((iO*iO*vc/lam+iC*iC*vo/(1-lam))/(iC+iO)**4)
                free_risk = _iv_interval(mp.iv.mpf(rt)**2*(vc/(lam*iC*iC)+vo/((1-lam)*iO*iO)))
                C, O = estimates[:2]
                kC, kO = estimates[2+2*j:4+2*j]
                quota = state.candidate.k/8
                point = (O*O*(kC-C*C)/quota+C*C*(kO-O*O)/(1-quota))/(C+O)**4
                free_point = stratified_free_energy_risk((C, O), (kC, kO), quota, rt)
                error = max(abs(point-risk.low), abs(risk.high-point))/point if point > 0 else np.inf
                risks[state.identifier] = {"point": float(point), "interval": risk, "relative_error_bound": float(error),
                                            "free_energy_point": free_point, "free_energy_interval": free_risk}
                relative.append(error)
            minimum_mse = 0.
            lowers = [value.get(str(production), {}).get("population_mse") for value in auxiliary.values()]
            if lowers and all(v is not None for v in lowers):
                minimum_mse = min(v.low for v in lowers)
            p_point = estimates[0]/sum(estimates[:2])
            squared_p_radius = max(abs(p_point-p.low), abs(p.high-p_point))**2
            mse_fraction = squared_p_radius/minimum_mse if minimum_mse > 0 else np.inf
            checks = {"population_halfwidth": p.width/2 <= .005,
                      "free_energy_halfwidth": f.width/2 <= .02,
                      "main_risk_relative_error": all(x <= .05 for x in relative),
                      "reference_error_relative_to_mse": mse_fraction <= .05}
            return {"status": "ok" if all(checks.values()) else "unresolved", "fallback_passed": all(checks.values()),
                    "population_interval": p, "free_energy_interval": f, "risk": risks,
                    "reference_squared_population_radius": squared_p_radius,
                    "conservative_mse_error_fraction": mse_fraction, "checks": checks,
                    "interpretation": "保守参考精度门；未通过时仍可由完整联合最终推断检验，但不能宣称本参考已通过"}
        finally:
            mp.iv.prec = old


def _reference_risks(estimates, raw_intervals, states, rt):

    result = {}
    for j, state in enumerate(states):
        I, K = np.asarray(estimates[:2]), np.asarray(estimates[2+2*j:4+2*j])
        row = {"quota_k": state.candidate.k, "population": {"point": None, "interval": None},
               "free_energy": {"point": None, "interval": None}, "status": "unresolved",
               "quantities": {"population": "N Var(p_C_hat)", "free_energy": "N Var(DeltaF_hat)"},
               "units": {"population": "dimensionless", "free_energy": "(kcal/mol)^2"}}
        result[state.identifier] = row
        if I.shape != (2,) or K.shape != (2,) or not np.isfinite([*I, *K]).all() or np.any(I <= 0):
            row["reason"] = "reference_point_integrals_invalid"
            continue
        quota = state.candidate.k/8
        row["population"]["point"] = stratified_risk(I, K, quota)
        row["free_energy"]["point"] = stratified_free_energy_risk(I, K, quota, rt)
        row["status"] = "point_available"
        if np.any(K-I*I < 0):
            row["point_warning"] = "negative_empirical_second_moment_kept"
        if raw_intervals is None:
            row["interval_reason"] = "missing_joint_reference_set"
            continue
        entries = [*raw_intervals[:2], *raw_intervals[2+2*j:4+2*j]]
        if any(ci.status != "ok" for ci in entries) or min(ci.low for ci in entries[:2]) <= 0:
            row["interval_reason"] = "reference_set_invalid_or_nonpositive"
            continue
        with _IV_LOCK:
            previous = mp.iv.prec
            try:
                mp.iv.prec = 128
                C, O, KC, KO = [mp.iv.mpf([ci.low, ci.high]) for ci in entries]
                vc, vo = KC-C*C, KO-O*O
                if vc.b < 0 or vo.b < 0:
                    row.update(status="incompatible", interval_reason="incompatible_reference_second_moment")
                    continue
                vc = mp.iv.mpf([max(0., _iv_interval(vc).low), _iv_interval(vc).high])
                vo = mp.iv.mpf([max(0., _iv_interval(vo).low), _iv_interval(vo).high])
                lam = mp.iv.mpf(state.candidate.k)/8
                p_risk = _iv_interval((O*O*vc/lam+C*C*vo/(1-lam))/(C+O)**4)
                f_risk = _iv_interval(mp.iv.mpf(rt)**2*(vc/(lam*C*C)+vo/((1-lam)*O*O)))
                row["population"]["interval"] = Interval(max(0., p_risk.low), p_risk.high)
                row["free_energy"]["interval"] = Interval(max(0., f_risk.low), f_risk.high)
                row["status"] = "point_and_interval_available"
            finally:
                mp.iv.prec = previous
    return result


def enrich_reference_risks(reference, state_quotas, rt):

    labels = list(reference["labels"])
    if len(set(labels)) != len(labels):
        raise ValueError("参考原始组件标签重复")
    index = {label: i for i, label in enumerate(labels)}
    names = list(dict.fromkeys(label[2:].rsplit("/", 1)[0] for label in labels if label.startswith("K/")))
    if any(name not in state_quotas for name in names):
        raise ValueError("补风险报告需要每个已冻结状态的实际配额")
    if any(isinstance(state_quotas[name], bool) or not isinstance(state_quotas[name], (int, np.integer))
           or state_quotas[name] not in range(1, 8) for name in names):
        raise ValueError("冻结配额必须是1到7的整数，不能重选或截断")
    ordered = ["I/0", "I/1"]+[f"K/{name}/{region}" for name in names for region in (0, 1)]
    if any(label not in index for label in ordered):
        raise ValueError("参考原始I/K组件不完整")
    estimates = np.asarray([float(reference["integral_estimates"][index[label]]) for label in ordered])
    raw = reference.get("integral_intervals")
    intervals = None
    if raw is not None:
        intervals = []
        for label in ordered:
            item = raw[index[label]]
            intervals.append(item if isinstance(item, Interval) else Interval(float(item["low"]), float(item["high"]), item.get("status", "ok")))
    states = [SimpleNamespace(identifier=name, candidate=SimpleNamespace(k=int(state_quotas[name]))) for name in names]
    output = dict(reference)
    output["stratified_risks"] = _reference_risks(estimates, intervals, states, rt)
    return json_value(output)


def _run_reference(base, states, queries, out, settings, seed, *, molecule_code=0,
                  base_mass=None, interior_boxes=None, diagnostics=None, progress=None,
                  min_hf_points=None):

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    settings = dict(settings)
    _validate_laplace_settings(settings)
    if isinstance(settings.get("reference_ranges"), (str, Path)):
        path = Path(settings["reference_ranges"])
        settings["reference_ranges"] = json.loads(path.read_text(encoding="utf-8"))
        settings["reference_ranges_source"] = str(path.resolve())
    progress = progress or (lambda message: None)
    adopted = _states(states)
    diagnostic_unresolved, diagnostic_records = [], []
    for record in diagnostics or []:
        if isinstance(record, dict) and (record.get("reference_evaluable") is False or
                                         getattr(record.get("candidate"), "status", "ok") != "ok"):
            diagnostic_unresolved.append({"id": record.get("id"), "status": "unresolved",
                                           "reason": "diagnostic_candidate_not_fitted", "row_retained": True})
        else:
            diagnostic_records.append(record)
    diagnostic_states = _states(diagnostic_records)
    all_states = adopted + diagnostic_states
    if not adopted or len({s.identifier for s in all_states}) != len(all_states):
        raise ValueError("参考需非空采用状态集，诊断ID也不得重叠")
    n, M = int(settings.get("reference_hf", 512)), int(settings.get("reference_cheap", 2**18))
    raw_prefixes = settings.get("reference_hf_prefixes")
    prefixes = [int(x) for x in raw_prefixes] if raw_prefixes is not None else [n]
    if (not prefixes or any(x < 2 for x in prefixes) or any(b <= a for a, b in zip(prefixes, prefixes[1:]))
            or prefixes[0] != n or prefixes[-1] > M):
        raise ValueError("reference_hf_prefixes须以reference_hf起始、严格递增且不超过reference_cheap")
    if min_hf_points is not None:
        min_hf_points = int(min_hf_points)
        if min_hf_points not in prefixes:
            raise ValueError(f"min_hf_points={min_hf_points}不在已冻结的参考前缀序列{prefixes}内")
    n_looks = len(prefixes)
    requested_mode = settings.get("reference_mode", "nested_control_variate")
    failure_policy = settings.get("reference_control_failure", "pilot_only_importance")
    if requested_mode not in ("nested_control_variate", "importance") or failure_policy not in ("pilot_only_importance", "fail"):
        raise ValueError("参考模式或预定控制失败策略非法")
    pilot_n = int(settings.get("reference_pilot", 256))
    if not 2 <= pilot_n <= 256 or not 2 <= n <= M:
        raise ValueError("先导须2–256点，正式参考需M≥n≥2")
    manifest = {"settings": settings, "seed": seed, "molecule_code": molecule_code,
                "reference_mixture": {"base": 0.75, "adopted": 0.25},
                "adopted": [_candidate_record(s) for s in adopted],
                "diagnostics": [_candidate_record(s) for s in diagnostic_states],
                "diagnostic_unresolved": diagnostic_unresolved,
                "domain": getattr(base.domain, "record", None), "flow": base.flow.artifact_identity(),
                "target_identity": getattr(queries, "target_identity", None),
                "base_mass_input": base_mass, "energy_anchor": queries.anchor,
                "interior_boxes": interior_boxes}
    manifest = json_value(manifest)
    manifest_path = out / "inputs.json"
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))

        original_anchor, current_anchor = dict(previous["energy_anchor"] or {}), dict(manifest["energy_anchor"] or {})
        original_anchor.pop("control_kcal_mol", None)
        current_anchor.pop("control_kcal_mol", None)
        previous["energy_anchor"], manifest["energy_anchor"] = original_anchor, current_anchor
        if previous != manifest:
            raise RunError("reference_inputs_changed", "恢复时冻结状态、字典、预算或参考输入发生改变")
    else:
        atomic_json(manifest_path, manifest)
    final_path = out / "result.json"
    if final_path.exists():
        existing = json.loads(final_path.read_text(encoding="utf-8"))
        if min_hf_points is None or int(existing.get("n_hf", 0)) >= min_hf_points:
            return existing
    if base_mass is None:
        base_mass = _mass_bank(base, queries, out, settings, seed, molecule_code, progress)
    base_mass = _sum_mass(base_mass)
    atomic_json(out / "mass_set.json", {"base": base_mass,
                                        "candidates": {s.identifier: s.constant_record for s in all_states}})
    mixture = DefensiveReference(base, [ReferenceState(s.features, s.alpha, s.candidate.k,
                                  np.log(s.masses), s.identifier) for s in adopted],
                                  math.log(base_mass["estimate"]))
    chunk_size = int(settings.get("reference_chunk_size", 1024))
    max_proposals = settings.get("max_rejection_proposals")
    pilot_rng = random_stream(seed, molecule_code, 0, "reference_pilot")
    pilot_files = _chunk_queries(base, mixture, all_states, queries, out / "pilot", pilot_n,
        "reference_pilot", pilot_rng, hf_count=pilot_n, chunk_size=chunk_size,
        max_proposals=max_proposals, progress=progress,
        control_mode="off" if requested_mode == "importance" else ("pilot_fallback" if failure_policy == "pilot_only_importance" else "pilot_strict"))
    pilot = _load_chunks(pilot_files, hf_only=True)
    pilot_failure_file = out / "pilot/control_failure.json"
    pilot_failure = json.loads(pilot_failure_file.read_text(encoding="utf-8")) if pilot_failure_file.exists() else None
    effective_mode = "importance" if requested_mode == "importance" or pilot_failure is not None else "nested_control_variate"
    pilot_use_control = effective_mode == "nested_control_variate"
    pilot_g, labels = _raw_integrands(base, pilot, all_states, adopted, base_mass, "hf_log_f")
    pilot_h = _raw_integrands(base, pilot, all_states, adopted, base_mass, "control_log_f")[0] if pilot_use_control else None
    frozen_path = out / "frozen_pilot.json"
    raw_b = fit_control_coefficients(pilot_g, pilot_h) if pilot_use_control else np.zeros(len(labels))
    frozen = _freeze_laplace(pilot_g, settings, adopted)
    specs = _kernel_specifications(adopted, frozen)
    total_components, component_upper_bound = _component_budget(settings, len(adopted),
        len(diagnostic_states)+len(diagnostic_unresolved), frozen, len(labels)+len(specs))
    pilot_density = _density_arrays(base, pilot, adopted, all_states, base_mass)
    indices = {s.identifier: j for j, s in enumerate(all_states)}
    state_lookup = {s.identifier: s for s in all_states}
    kernel_b = []
    for spec in specs:
        state, j = state_lookup[spec["state"]], indices[spec["state"]]
        g = _kernel(pilot, *pilot_density, j, state, spec, "hf_log_f")
        h = _kernel(pilot, *pilot_density, j, state, spec, "control_log_f") if pilot_use_control else None
        kernel_b.append(float(fit_control_coefficients(g[:, None], h[:, None])[0]) if pilot_use_control else 0.)
    frozen_record = {"laplace": frozen, "raw_coefficients": raw_b.tolist(), "kernel_coefficients": kernel_b,
                     "raw_labels": labels, "kernel_specs": specs, "pilot_n": pilot_n,
                     "pilot_reused_in_reference": False, "requested_mode": requested_mode,
                     "frozen_mode": effective_mode, "control_failure_policy": failure_policy,
                     "pilot_control_failure": pilot_failure, "total_components": total_components,
                     "global_component_upper_bound": component_upper_bound}
    if frozen_path.exists() and json.loads(frozen_path.read_text(encoding="utf-8")) != json_value(frozen_record):
        raise RunError("reference_pilot_changed", "已冻结先导控制或节点与当前计算不一致")
    atomic_json(frozen_path, frozen_record)
    allocation = float(settings.get("inference", {}).get("reference_delta", 1/360)) / (n_looks * 3 * total_components)
    if n_looks > 1:
        g_step = math.gcd(chunk_size, *prefixes)
        main_chunk_size = g_step if g_step >= 16 else min(chunk_size, prefixes[0])
    else:
        main_chunk_size = chunk_size

    def _evaluate_look(look_index, n_k, look_dir):
        look_result_path = look_dir / "result.json"
        if n_looks > 1 and look_result_path.exists():
            saved_look = json.loads(look_result_path.read_text(encoding="utf-8"))
            saved_issues = saved_look.get("issues", [])
            has_range_issue = any(
                issue == "missing_reference_range_certificate"
                or issue.startswith("reference_range_identity_mismatch")
                or issue in ("reference_target_identity_missing", "unallocated_reference_range_coverage_error")
                for issue in saved_issues
            )
            return saved_look, has_range_issue, saved_look.get("main_control_failure")
        if n_looks > 1:
            look_dir.mkdir(parents=True, exist_ok=True)
        rng = random_stream(seed, molecule_code, 0, "reference")
        requested_draws = M if pilot_use_control else n_k
        files = _chunk_queries(base, mixture, all_states, queries, out / "main", requested_draws, "reference", rng,
                              hf_count=n_k, chunk_size=main_chunk_size, max_proposals=max_proposals, progress=progress,
                              control_mode="cv" if pilot_use_control else "off")
        cheap = _load_chunks(files, max_rows=requested_draws)
        hf = _load_chunks(files, hf_only=True, max_rows=n_k)
        main_failure_file = out / "main/control_failure.json"
        main_failure = json.loads(main_failure_file.read_text(encoding="utf-8")) if main_failure_file.exists() else None
        use_control = pilot_use_control and main_failure is None
        g, labels_check = _raw_integrands(base, hf, all_states, adopted, base_mass, "hf_log_f")
        h = _raw_integrands(base, cheap, all_states, adopted, base_mass, "control_log_f")[0] if use_control else None
        if labels_check != labels:
            raise RunError("reference_components_changed", "参考开始后标量组件发生变化")
        estimates, variances = zip(*[_point_control(g[:, j], h[:, j] if h is not None else None, raw_b[j]) for j in range(len(labels))])
        estimates, variances = np.asarray(estimates), np.asarray(variances)
        raw_arrays = dict(hf=g, coefficients=raw_b, estimates=estimates, variance_estimates=variances, labels=np.asarray(labels))
        if h is not None:
            raw_arrays["cheap"] = h
        atomic_npz(look_dir / "raw_integrands.npz", **raw_arrays)
        ranges = _read_ranges(settings, all_states, queries, use_control=use_control)
        errors, raw_intervals, kernel_intervals = [], None, None
        range_issues = _range_identity_issues(ranges, base, queries, labels, use_control=use_control)
        errors.extend(range_issues)
        if main_failure is not None:
            errors.append("main_control_failed_cv_protocol_unresolved_direct_diagnostic_only")
        density_hf = _density_arrays(base, hf, adopted, all_states, base_mass)
        density_cheap = _density_arrays(base, cheap, adopted, all_states, base_mass)
        density_bounds = None
        if not range_issues:
            try:
                density_bounds = {key: (_density_arrays(base, data, adopted, all_states, base_mass, "lower"),
                                        _density_arrays(base, data, adopted, all_states, base_mass, "upper"))
                                  for key, data in (("hf", hf), ("cheap", cheap))}
            except RunError as error:
                errors.append(str(error))
        if not range_issues and density_bounds is not None:
            gl, _ = _raw_integrands(base, hf, all_states, adopted, base_mass, "hf_log_f", "upper", density_bounds["hf"][1])
            gu, _ = _raw_integrands(base, hf, all_states, adopted, base_mass, "hf_log_f", "lower", density_bounds["hf"][0])
            hl = _raw_integrands(base, cheap, all_states, adopted, base_mass, "control_log_f", "upper", density_bounds["cheap"][1])[0] if use_control else None
            hu = _raw_integrands(base, cheap, all_states, adopted, base_mass, "control_log_f", "lower", density_bounds["cheap"][0])[0] if use_control else None
            gr = np.asarray(ranges["g"], float)
            hr = np.asarray(ranges["h"], float) if use_control else None
            if gr.shape != (len(labels), 2) or (use_control and hr.shape != gr.shape):
                raise ValueError("参考g/h范围数组与冻结标签不匹配")
            raw_intervals = [_control_interval(gl[:, j], gu[:, j], hl[:, j] if use_control else None,
                                               hu[:, j] if use_control else None, raw_b[j], gr[j], hr[j] if use_control else None, allocation)
                             for j in range(len(labels))]
            outer_arrays = dict(g_lower=gl, g_upper=gu)
            if use_control:
                outer_arrays.update(h_lower=hl, h_upper=hu)
            atomic_npz(look_dir / "raw_integrand_outer_observations.npz", **outer_arrays)
            kernel_intervals = []
        point_kernels = []
        kernel_folder = look_dir / "laplace_kernels"
        for i, (spec, b) in enumerate(zip(specs, kernel_b)):
            state, j = state_lookup[spec["state"]], indices[spec["state"]]
            path = kernel_folder / f"component-{i:06d}.npz"
            result_file = path.with_suffix(".json")
            if result_file.exists():
                saved = json.loads(result_file.read_text(encoding="utf-8"))
                point_kernels.append(saved["estimate"])
                if kernel_intervals is not None:
                    interval = saved.get("interval")
                    if interval is None:
                        raise RunError("reference_kernel_changed", "不能把无证书核结果静默升级为已认证")
                    kernel_intervals.append(Interval(interval["low"], interval["high"], interval["status"]))
                continue
            gk = _kernel(hf, *density_hf, j, state, spec, "hf_log_f")
            hk = _kernel(cheap, *density_cheap, j, state, spec, "control_log_f") if use_control else None
            estimate, variance = _point_control(gk, hk, b)
            point_kernels.append(estimate)
            interval = None
            if kernel_intervals is not None:
                _, gl, gu = _kernel(hf, *density_hf, j, state, spec, "hf_log_f",
                                    density_lower=density_bounds["hf"][0], density_upper=density_bounds["hf"][1])
                hl, hu = None, None
                if use_control:
                    _, hl, hu = _kernel(cheap, *density_cheap, j, state, spec, "control_log_f",
                                        density_lower=density_bounds["cheap"][0], density_upper=density_bounds["cheap"][1])
                g_cap = _kernel_bound(spec, len(adopted), state, ranges.get("log_v_bounds"))
                h_cap = _kernel_bound(spec, len(adopted), state, ranges.get("control_log_v_bounds")) if use_control else g_cap
                interval = _control_interval(gl, gu, hl, hu, b, (0., g_cap), (0., h_cap), allocation)
                kernel_intervals.append(interval)

            kernel_arrays = {"hf": gk}
            if hk is not None:
                kernel_arrays["cheap_block_means"] = np.asarray([hk[start:start+main_chunk_size].mean() for start in range(0, len(hk), main_chunk_size)])
            atomic_npz(path, **kernel_arrays)
            atomic_json(result_file, {"spec": spec, "coefficient": b, "estimate": estimate,
                                     "point_coefficient": b if use_control else 0.,
                                     "variance_estimate": variance, "interval": interval,
                                     "cheap_raw_recipe": "main/chunk-*.npz + frozen_pilot.json; exact deterministic kernel"})
            if i % 64 == 0:
                progress(f"reference-laplace {i + 1}/{len(specs)}")
        point_auxiliary = {}
        I_C, I_O = estimates[:2]
        if min(I_C, I_O) > 0:
            for state in adopted:
                j = indices[state.identifier]
                laws = []
                for R in (0, 1):
                    select = hf["region"] == R
                    if not select.any():
                        laws = []
                        break
                    weights = np.exp(density_hf[1][select, j]-density_hf[0][select])
                    probabilities = weights / weights.sum()
                    log_values = np.log(state.masses[R])+hf["hf_log_f"][select]-hf["log_pre"][select]+hf["tilt"][select, j]
                    laws.append(RegionalLaw(np.exp(log_values), probabilities))
                point_auxiliary[state.identifier] = {}
                for prefix in frozen["endpoints"][state.identifier]:
                    if len(laws) != 2:
                        point_auxiliary[state.identifier][str(prefix)] = {"status": "reference_region_not_sampled"}
                        continue
                    nC = prefix * state.candidate.k // 8
                    point_auxiliary[state.identifier][str(prefix)] = finite_sample_functionals(laws[0], laws[1], nC,
                        prefix-nC, I_C, I_O, rt=queries.rt)
        else:
            errors.append("nonpositive_reference_partition_estimate")
        direct_diagnostic_intervals = raw_intervals if main_failure is not None else None
        if main_failure is not None:
            raw_intervals, kernel_intervals = None, None
        I_intervals = raw_intervals[:2] if raw_intervals is not None else None
        auxiliary = _auxiliary_bounds(adopted, all_states, frozen, specs, kernel_intervals, I_intervals, ranges, queries.rt)
        precision = _reference_precision(estimates, raw_intervals, adopted, auxiliary,
                                          int(settings.get("production", 512)), queries.rt)
        if not precision["fallback_passed"]:
            errors.append("reference_precision_unresolved")
        if any(item.get("status") != "ok" for rows in auxiliary.values() for item in rows.values()):
            errors.append("conditional_functional_set_unresolved")
        interval_record = [ci.to_dict() for ci in raw_intervals] if raw_intervals is not None else None
        stratified_risks = _reference_risks(estimates, raw_intervals, all_states, queries.rt)
        population = float(I_C/(I_C+I_O)) if min(I_C, I_O) > 0 else None
        free_energy = float(-queries.rt*np.log(I_C/I_O)) if min(I_C, I_O) > 0 else None
        look_res = json_value({
            "status": "ok" if not errors and raw_intervals is not None and all(ci.status == "ok" for ci in raw_intervals) else "unresolved",
            "issues": errors, "population": population, "free_energy": free_energy,
            "labels": labels, "integral_estimates": estimates, "integral_intervals": interval_record,
            "variance_estimates": variances, "conditional_auxiliary_point": point_auxiliary,
            "stratified_risks": stratified_risks,
            "conditional_auxiliary_intervals": auxiliary, "n_hf": n_k, "n_cheap": len(h) if h is not None else 0,
            "reference_draws": len(cheap["y"]), "requested_mode": requested_mode, "frozen_mode": effective_mode,
            "analysis_mode": "direct_importance_diagnostic" if main_failure is not None else effective_mode,
            "pilot_control_failure": pilot_failure, "main_control_failure": main_failure,
            "direct_diagnostic_intervals": direct_diagnostic_intervals,
            "fixed_coefficient_protocol_completed": main_failure is None,
            "pilot_hf": pilot_n, "pilot_reused": False, "density_constants": {"base": base_mass},
            "precision": precision,
            "total_components": total_components, "allocation_per_bound": allocation,
            "global_component_upper_bound": component_upper_bound,
            "raw_data": {"pilot": [str(p) for p in pilot_files], "reference": [str(p) for p in files],
                         "kernels": str(kernel_folder), "frozen": str(frozen_path)},
            "point_density_status": "estimated_normalizers_jointly_propagated_when_certificate_available",
            "input_identity": {"domain": getattr(base.domain, "record", None),
                               "flow_artifact": base.flow.artifact_identity(),
                               "target_identity": getattr(queries, "target_identity", None)},
            "input_manifest": str(manifest_path),
            "diagnostic_states_in_mixture": False,
            "diagnostic_unresolved": diagnostic_unresolved,
            "interpretation": "共同参考及有限样本辅助量不替代独立生产的实际点估计；范围/常数/尾部未决不算通过",
        })
        if n_looks > 1:
            atomic_json(look_result_path, look_res)
        return look_res, bool(range_issues), main_failure

    look_history = []
    selected_result = None
    selected_look_idx = 1
    selected_look_dir = out
    stopping_reason = "single_look_completed"
    for look_idx, n_k in enumerate(prefixes, start=1):
        look_dir = out if n_looks == 1 else out / f"look-{look_idx:02d}-{n_k}"
        look_res, has_range_issue, main_failure = _evaluate_look(look_idx, n_k, look_dir)
        look_history.append({
            "look": look_idx, "n_hf": n_k, "status": look_res["status"],
            "issues": list(look_res.get("issues", [])),
            "checks": dict(look_res.get("precision", {}).get("checks", {})),
        })
        selected_result, selected_look_idx, selected_look_dir = look_res, look_idx, look_dir
        if has_range_issue:
            stopping_reason = "missing_or_invalid_range_certificate"
            break
        if main_failure is not None:
            stopping_reason = "main_control_failed"
            break
        if look_res.get("precision", {}).get("status") == "incompatible":
            stopping_reason = "incompatible_reference_set"
            break
        if min_hf_points is not None and n_k < min_hf_points:
            continue
        if look_res["status"] == "ok":
            stopping_reason = "precision_met"
            break
        if look_idx == n_looks:
            stopping_reason = "max_planned_looks_exhausted"
            break

    result = dict(selected_result)
    if n_looks > 1:
        result.update({
            "planned_hf_prefixes": prefixes,
            "planned_looks": n_looks,
            "selected_look": selected_look_idx,
            "stopping_reason": stopping_reason,
            "look_history": look_history,
        })
        selected_raw = selected_look_dir / "raw_integrands.npz"
        if selected_raw.exists() and selected_raw != out / "raw_integrands.npz":
            with np.load(selected_raw, allow_pickle=False) as saved_raw:
                atomic_npz(out / "raw_integrands.npz", **{k: saved_raw[k] for k in saved_raw.files})
    atomic_json(final_path, result)
    return json_value(result)


def run_reference(base, states, queries, out, settings, seed, *, molecule_code=0,
                  base_mass=None, interior_boxes=None, diagnostics=None, progress=None,
                  min_hf_points=None):
    start, cpu = time.perf_counter(), time.process_time()
    success = False
    try:
        result = _run_reference(base, states, queries, out, settings, seed, molecule_code=molecule_code,
                                base_mass=base_mass, interior_boxes=interior_boxes, diagnostics=diagnostics,
                                progress=progress, min_hf_points=min_hf_points)
        success = True
        return result
    finally:
        queries.ledger.record("reference", "reference_stage_span", time.perf_counter()-start,
                              cpu_seconds=time.process_time()-cpu, success=success,
                              details={"child_resource_events_recorded_separately": True,
                                       "scope": "pilot, constants, real queries, inference, checkpoint I/O"})
