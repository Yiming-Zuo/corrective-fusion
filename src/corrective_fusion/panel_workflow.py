from __future__ import annotations

from fractions import Fraction
import itertools
import json
import math
from pathlib import Path

import numpy as np

from .config import resolve_path
from .panel import (RunCertificate, betting_upper, bias_gate, constant_variance_gate,
                    halfwidth_gate, paired_cost_gate, summarize_panel, _interval_context, _iv_lower, _iv_upper)
from .physical.inference import stratified_risk, stratified_free_energy_risk
from .runtime import json_value
from .molecules import molecule_label


METHODS = ("ss", "mv")
PAPER_MOLECULES = ("F1", "F2", "F3", "F4")


def _number(value):
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if np.isfinite(result) else None


def _interval(value):
    if hasattr(value, "low"):
        values = [value.low, value.high]
        status = value.status
    elif isinstance(value, dict):
        values = [value.get("low"), value.get("high")]
        status = value.get("status", "ok")
    else:
        values, status = value, "ok"
    if values is None or len(values) != 2:
        return None
    values = [_number(v) for v in values]
    if any(v is None for v in values) or values[0] > values[1] or status not in ("ok", "numerically_unresolved_outer_bound"):
        return None
    return np.asarray(values)


def _missing(reason, **details):
    return {"status": "undecided", "reason": reason, **details}


def _read_certificates(config, certificates):
    if certificates is None:
        certificates = config.get("physical", {}).get("panel_certificates")
    if isinstance(certificates, (str, Path)):
        certificates = json.loads(resolve_path(config, certificates).read_text(encoding="utf-8"))
    result = dict(certificates or {})
    runtime = config.get("physical", {}).get("runtime_certificate")
    if "runtime" not in result and runtime:
        result["runtime"] = (dict(runtime) if isinstance(runtime, dict)
                             else json.loads(resolve_path(config, runtime).read_text(encoding="utf-8")))
    constants = config.get("physical", {}).get("constant_contribution_certificate")
    if "constant_effect" not in result and constants:
        result["constant_effect"] = (dict(constants) if isinstance(constants, dict)
                                     else json.loads(resolve_path(config, constants).read_text(encoding="utf-8")))
    return result


def _scope_valid(record, *, allowed_coverage_errors=(0.,)):
    return (isinstance(record, dict) and bool(record.get("certificate_id"))
            and bool(record.get("provenance", record.get("basis")))
            and record.get("covers_all_reachable_states") is True
            and _number(record.get("coverage_error", 0.)) in allowed_coverage_errors)


def _coverage_issues(certificates):
    records = [(name, certificates.get(name), (0.,)) for name in ("risk_bounds", "functional_bounds")]
    records += [(f"weight_ranges/{name}", row, (0.,)) for name, row in certificates.get("weight_ranges", {}).items()]
    records += [(f"constant_variance/{molecule}/{method}", row, (0.,))
                for molecule, methods in certificates.get("constant_variance", {}).items() for method, row in methods.items()]
    records.append(("runtime", certificates.get("runtime"), (0., 1/720)))
    return [{"certificate": name, "coverage_error": record.get("coverage_error"),
             "reason": "unallocated_certificate_coverage_error", "used": False}
            for name, record, allowed in records if isinstance(record, dict)
            and _number(record.get("coverage_error", 0.)) not in allowed]


def _risk_point(reference, state_id, k, *, observable="population", rt=.59616):
    labels = reference.get("labels", [])
    estimates = reference.get("integral_estimates")
    if estimates is None:
        return None
    index = {label: i for i, label in enumerate(labels)}
    keys = ("I/0", "I/1", f"K/{state_id}/0", f"K/{state_id}/1")
    if any(key not in index for key in keys):
        return None
    values = [_number(estimates[index[key]]) for key in keys]
    if any(v is None for v in values) or min(values[:2]) <= 0:
        return None
    if observable == "population":
        return stratified_risk(values[:2], values[2:], k/8)
    if observable == "free_energy":
        return stratified_free_energy_risk(values[:2], values[2:], k/8, rt)
    raise ValueError("未知渐近风险观测量")


def _risk_interval(reference, state_id, k, *, with_reason=False, observable="population", rt=.59616):
    def result(value, reason=None):
        return (value, reason) if with_reason else value
    labels, raw = reference.get("labels", []), reference.get("integral_intervals")
    if raw is None:
        return result(None, "missing_reference_integral_intervals")
    index = {label: i for i, label in enumerate(labels)}
    keys = ("I/0", "I/1", f"K/{state_id}/0", f"K/{state_id}/1")
    if any(key not in index for key in keys):
        return result(None, "missing_reference_raw_component")
    bounds = [_interval(raw[index[key]]) for key in keys]
    if any(v is None for v in bounds) or min(bounds[0][0], bounds[1][0]) <= 0:
        return result(None, "reference_integral_set_invalid_or_nonpositive")
    iv = _interval_context()
    C, O, KC, KO = [iv.mpf(v.tolist()) for v in bounds]
    vc, vo = KC-C*C, KO-O*O
    if vc.b < 0 or vo.b < 0:
        return result(None, "incompatible_reference_second_moment:K_R_upper<I_R_lower_squared")
    vc = iv.mpf([max(0., _iv_lower(vc)), max(0., _iv_upper(vc))])
    vo = iv.mpf([max(0., _iv_lower(vo)), max(0., _iv_upper(vo))])
    lam = iv.mpf(int(k))/8
    if observable == "population":
        value = (O*O*vc/lam+C*C*vo/(1-lam))/(C+O)**4
    elif observable == "free_energy":
        value = iv.mpf(float(rt))**2*(vc/(lam*C*C)+vo/((1-lam)*O*O))
    else:
        raise ValueError("未知渐近风险观测量")
    return result(np.asarray([max(0., _iv_lower(value)), _iv_upper(value)]))


def _conditional_interval(reference, state_id, prefix, field):
    if prefix is None:
        return None
    row = reference.get("conditional_auxiliary_intervals", {}).get(state_id, {}).get(str(prefix), {})
    value = _interval(row.get(field))
    if field == "population_mse" and value is not None:
        if value[1] < 0 or value[0] > 1:
            return None
        value = np.asarray([max(0., value[0]), min(1., value[1])])
    return value


def _collect(results, config):
    settings = config["physical"]
    rt = float(config.get("rt_kcal_mol", .59616))
    molecules = tuple(item["id"] if isinstance(item, dict) else item for item in config["molecules"])
    groups, batches = int(settings["groups"]), int(settings["production_batches"])
    expected_n = int(settings["production"])
    records, references, failures, group_index, diagnostic_rows = [], {}, [], {}, []
    for molecule in molecules:
        result = results.get(molecule)
        if result is None:
            failures.append(f"{molecule}:missing_molecule")
            continue
        reference = result.get("reference", {})
        references[molecule] = {"p": _number(reference.get("population")),
                                "free_energy": _number(reference.get("free_energy"))}
        costs = {(r.get("group"), r.get("batch"), r.get("method"), r.get("endpoint")): r
                 for r in result.get("deployment_costs", {}).get("deployments", [])}
        actual_groups = {}
        for group in result.get("groups", []):
            group_id = group.get("group")
            if group_id in actual_groups:
                raise ValueError(f"重复分子/组：{molecule}/{group_id}")
            actual_groups[group_id] = group
        if set(actual_groups) - set(range(groups)):
            raise ValueError(f"{molecule} 出现冻结设计之外的组")
        for group_id in range(groups):
            group = actual_groups.get(group_id)
            if group is None or "decision" not in group:
                failures.append(f"{molecule}/g{group_id}:missing_or_failed_group")
                continue
            group_index[(molecule, group_id)] = group
            decision, candidates = group["decision"], group["candidates"]
            production = {b.get("batch"): b for b in group.get("production", [])}
            if len(production) != len(group.get("production", [])) or set(production)-set(range(batches)):
                raise ValueError("生产批次重复或不属于冻结设计")
            for method, decision_key in (("ss", "baseline"), ("mv", "multiview")):
                adopted = decision.get(decision_key)
                candidate = candidates.get(adopted, {})
                k = candidate.get("k")
                if k not in range(1, 8):
                    failures.append(f"{molecule}/g{group_id}/{method}:invalid_adopted_quota")
                    continue
                risk = _risk_point(reference, f"g{group_id}/{method}", k)
                risk_f = _risk_point(reference, f"g{group_id}/{method}", k, observable="free_energy", rt=rt)
                for batch_id in range(batches):
                    batch = production.get(batch_id, {})
                    row = {"molecule": molecule, "group": group_id, "batch": batch_id,
                           "method": method, "status": "failed", "risk": risk, "free_energy_risk": risk_f}
                    if batch.get("status") not in ("complete", "partially_failed") or method not in batch.get("methods", {}):
                        failures.append(f"{molecule}/g{group_id}/b{batch_id}/{method}:production_failed_or_missing")
                        row["endpoint_status"] = {"equal_budget": "failed", "equal_precision": "failed"}
                        records.append(row)
                        continue
                    method_row = batch["methods"][method]
                    if method_row.get("candidate") != adopted or method_row.get("quota_k") != k:
                        raise ValueError("生产状态与该组一次验证实际采用的状态不一致")
                    budget = method_row.get("endpoints", {}).get("equal_budget", {})
                    star = method_row.get("endpoints", {}).get("equal_precision", {})
                    row["endpoint_status"] = {"equal_budget": budget.get("status", "missing"),
                                               "equal_precision": star.get("status", "missing")}
                    row["endpoint_reasons"] = {"equal_budget": budget.get("reason"), "equal_precision": star.get("reason")}
                    if budget.get("status") != "complete" or budget.get("n") != expected_n:
                        failures.append(f"{molecule}/g{group_id}/b{batch_id}/{method}:fixed_budget_endpoint_missing")
                    else:
                        row.update(status="complete", p512=_number(budget.get("estimate", {}).get("population")),
                                   f512=_number(budget.get("estimate", {}).get("free_energy")))
                    if star.get("status") == "complete":
                        if star.get("n") != candidate.get("n_star") or candidate.get("n_star") is None:
                            raise ValueError("生产n*与校准冻结的n*不符")
                        row.update(pstar=_number(star.get("estimate", {}).get("population")),
                                   fstar=_number(star.get("estimate", {}).get("free_energy")),
                                   halfwidth=_number(star.get("interval", {}).get("half_width")))
                    else:
                        row.update(pstar=None, fstar=None, halfwidth=None)
                    for endpoint, name in (("equal_budget", "budget_wall_hours"), ("equal_precision", "wall_hours")):
                        cost = costs.get((group_id, batch_id, method, endpoint), {})
                        value = _number(cost.get("cold_start_seconds"))
                        row[name] = value/3600 if (row["endpoint_status"][endpoint] == "complete"
                            and value is not None and cost.get("status") == "reconstructed") else None
                    records.append(row)
            diagnostics = group.get("diagnostics", {})
            for name, candidate in diagnostics.get("candidates", {}).items():
                metadata = diagnostics.get("metadata", {}).get(name, {})
                status = candidate.get("status", "ok")
                state_id = f"g{group_id}/diagnostic/{name}"
                risk = _risk_point(reference, state_id, candidate.get("k", 4)) if status == "ok" else None
                risk_f = _risk_point(reference, state_id, candidate.get("k", 4), observable="free_energy", rt=rt) if status == "ok" else None
                risk_ci, risk_reason = (_risk_interval(reference, state_id, candidate.get("k", 4), with_reason=True)
                                        if risk is not None else (None, "diagnostic_candidate_or_reference_unresolved"))
                diagnostic_rows.append({"molecule": molecule, "group": group_id, "name": name,
                    "risk": risk, "interval": risk_ci, "interval_reason": risk_reason,
                    "free_energy_risk": risk_f,
                    "free_energy_risk_interval": _risk_interval(reference, state_id, candidate.get("k", 4),
                        observable="free_energy", rt=rt) if risk_f is not None else None,
                    "quota_k": candidate.get("k"), "status": "point_available" if risk is not None else "undecided",
                    "metadata": metadata, "production_arm": False, "adoption_filter": False})
    summary = summarize_panel(records, references, molecules=molecules, groups=groups, batches=batches)
    budget_cost = {}
    for method in METHODS:
        values = [r.get("budget_wall_hours") for r in records if r["method"] == method]
        budget_cost[method] = float(np.mean(values)) if len(values) == len(molecules)*groups*batches and all(v is not None for v in values) else None
    summary["fixed_budget_cold_start_hours_point"] = budget_cost
    for method, method_summary in summary.get("methods", {}).items():
        values = []
        for molecule, molecule_summary in method_summary.get("molecules", {}).items():
            selected = [r for r in records if r["molecule"] == molecule and r["method"] == method]
            value = (float(np.mean([r["free_energy_risk"] for r in selected])) if len(selected) == groups*batches
                     and all(r["status"] == "complete" and _number(r.get("free_energy_risk")) is not None for r in selected) else None)
            molecule_summary["free_energy_risk"] = value
            values.append(value)
        method_summary["free_energy_risk"] = float(np.mean(values)) if values and all(v is not None for v in values) else None
    if all(method in summary.get("methods", {}) for method in METHODS):
        numerator, denominator = (summary["methods"][method].get("free_energy_risk") for method in ("mv", "ss"))
        summary["ratios"]["free_energy_risk"] = numerator/denominator if numerator is not None and denominator is not None and denominator > 0 else None
    summary["risk_definitions"] = {"risk": "V_p = N Var(p_C_hat), primary gate",
                                   "free_energy_risk": "V_F = N Var(DeltaF_hat), (kcal/mol)^2; distinct from finite-sample free-energy MSE"}
    summary["by_endpoint"] = _endpoint_point_summary(records, references, molecules, groups, batches)
    return molecules, records, group_index, summary, diagnostic_rows, failures


def _endpoint_point_summary(records, references, molecules, groups, batches):

    expected = [(m, g, b) for m in molecules for g in range(groups) for b in range(batches)]
    index = {(r["molecule"], r["group"], r["batch"], r["method"]): r for r in records}
    output = {}
    for endpoint, pfield, ffield, tfield in (("equal_budget", "p512", "f512", "budget_wall_hours"),
                                           ("equal_precision", "pstar", "fstar", "wall_hours")):
        output[endpoint] = {}
        for method in METHODS:
            rows = [index.get((*key, method)) for key in expected]
            missing = [f"{m}/g{g}/b{b}" for (m, g, b), row in zip(expected, rows) if row is None
                       or row.get("endpoint_status", {}).get(endpoint) != "complete"
                       or _number(row.get(pfield)) is None or _number(row.get(ffield)) is None]
            if missing:
                output[endpoint][method] = {"status": "undecided", "missing_or_failed": missing,
                    "expected_records": len(expected), "complete_records": len(expected)-len(missing),
                    "reason": "不计算只保留成功批次的条件均值"}
                continue
            per_molecule = {}
            for molecule in molecules:
                selected = [row for row in rows if row["molecule"] == molecule]
                p = _number(references.get(molecule, {}).get("p"))
                f = _number(references.get(molecule, {}).get("free_energy"))
                times = [row.get(tfield) for row in selected]
                per_molecule[molecule] = {
                    "population_mean": float(np.mean([row[pfield] for row in selected])),
                    "mse_population": float(np.mean([(row[pfield]-p)**2 for row in selected])) if p is not None else None,
                    "signed_free_energy_bias": float(np.mean([row[ffield]-f for row in selected])) if f is not None else None,
                    "cold_start_hours_point": float(np.mean(times)) if all(t is not None for t in times) else None}
            mse = [row["mse_population"] for row in per_molecule.values()]
            bias = [row["signed_free_energy_bias"] for row in per_molecule.values()]
            output[endpoint][method] = {"status": "point_estimates_complete", "molecules": per_molecule,
                "expected_records": len(expected), "complete_records": len(expected),
                "mse_population": float(np.mean(mse)) if all(x is not None for x in mse) else None,
                "mean_absolute_free_energy_bias": float(np.mean(np.abs(bias))) if all(x is not None for x in bias) else None,
                "formal_status": "另按完整面板的适用门判断，点值不代表通过"}
    return output


def _broadcast_bound(value, molecules, groups, *, default=None):
    if value is None:
        value = default
    if value is None:
        return None
    if isinstance(value, dict):
        if any(m not in value for m in molecules):
            return None
        array = np.asarray([value[m] for m in molecules], dtype=float)
    else:
        array = np.asarray(value, dtype=float)
    if array.ndim == 0:
        array = np.full((len(molecules), groups), float(array))
    elif array.shape == (len(molecules),):
        array = np.repeat(array[:, None], groups, axis=1)
    if array.shape != (len(molecules), groups) or not np.isfinite(array).all():
        return None
    return array


def _linear_gate(intervals, lower, upper, *, threshold=0., denominator=None, delta=Fraction(1, 360)):
    if intervals is None or lower is None or upper is None or not np.isfinite(intervals).all():
        return _missing("缺少完整独立块的联合辅助区间或全可达状态范围")
    values = np.asarray(intervals)
    lo, hi = values[..., 0].ravel(), values[..., 1].ravel()
    a, b = np.asarray(lower).ravel(), np.asarray(upper).ravel()
    if np.any(lo > b) or np.any(hi < a):
        return {"status": "incompatible", "reason": "辅助区间与全状态范围证书不相交"}
    lo, hi = np.maximum(lo, a), np.minimum(hi, b)
    upper_mean = betting_upper(hi, b, delta)
    lower_mean = -betting_upper(-lo, -a, delta)
    denominator_lower = None
    if denominator is not None:
        d = np.asarray(denominator)
        if not np.isfinite(d).all() or np.any(d[..., 1] < 0):
            return _missing("比值分母没有有效的非负条件量集合")
        denominator_lower = -betting_upper(-np.maximum(0., d[..., 0].ravel()), np.zeros(len(lo)), delta)
    positive_denominator = denominator is None or denominator_lower > 0
    passed = upper_mean < threshold and positive_denominator
    if threshold != 0:
        passed = upper_mean <= threshold and positive_denominator
    return {"status": "pass" if passed else ("refuted" if lower_mean > threshold and positive_denominator else "undecided"),
            "upper": upper_mean, "lower": lower_mean, "threshold": threshold,
            "denominator_lower": denominator_lower, "independent_blocks": len(lo),
            "delta": float(delta), "uncertainty": "共同参考/常数集合的安全外包；未假定辅助量相互独立"}


def _risk_bounds(certificates, molecules, groups):
    block = certificates.get("risk_bounds")
    if _scope_valid(block):
        fields = {name: _broadcast_bound(block.get(name), molecules, groups)
                  for name in ("base_risk_upper", "candidate_risk_upper", "validation_error_probability")}
        if all(value is not None for value in fields.values()):
            if any(np.any(fields[name] < 0) for name in fields) or np.any(fields["validation_error_probability"] > 1):
                raise ValueError("风险和验证错误概率的全状态界非法")
            return fields
    ranges = certificates.get("weight_ranges", {})
    derived = {name: [] for name in ("base_risk_upper", "candidate_risk_upper", "validation_error_probability")}
    iv = _interval_context()
    for molecule in molecules:
        record = ranges.get(molecule, {})
        if not _scope_valid(record):
            return None
        bound = np.asarray(record.get("log_v_bounds"), dtype=float)
        if bound.shape != (2, 2) or not np.isfinite(bound).all() or np.any(bound[:, 0] > bound[:, 1]):
            return None
        halfwidth = [(iv.mpf(row[1])-iv.mpf(row[0]))/2 for row in bound]
        kappa = [((iv.exp(x)-iv.exp(-x))/2)**2 for x in halfwidth]
        expanded = [iv.exp(4)*(1+k)-1 for k in kappa]
        def maximum(k):
            return max(_iv_upper((k[0]/(iv.mpf(n)/8)+k[1]/(1-iv.mpf(n)/8))/16) for n in (1, 7))
        base_upper, candidate_upper = maximum(kappa), maximum(expanded)
        if not np.isfinite([base_upper, candidate_upper]).all():
            return None
        derived["base_risk_upper"].append(base_upper)
        derived["candidate_risk_upper"].append(candidate_upper)

        derived["validation_error_probability"].append(float(record.get("validation_error_probability", 1/180)))
    return {key: np.repeat(np.asarray(value)[:, None], groups, axis=1) for key, value in derived.items()}


def _risk_gate(intervals, bounds):
    if intervals is None or bounds is None:
        return _missing("缺少实际采用状态的参考风险集合，或V0/Vmax/验证错误的全路径证书")
    ss, mv = intervals["ss"], intervals["mv"]
    if ss is None or mv is None:
        return _missing("至少一个采用状态的风险集合未建立")
    base, maximum, epsilon = (bounds[k] for k in ("base_risk_upper", "candidate_risk_upper", "validation_error_probability"))
    if np.any(ss[..., 0] > maximum) or np.any(mv[..., 0] > maximum):
        return {"status": "incompatible", "reason": "实际采用状态的参考风险集合超出全状态Vmax证书"}
    ss = np.stack((np.maximum(ss[..., 0], 0), np.minimum(ss[..., 1], maximum)), axis=-1)
    mv = np.stack((np.maximum(mv[..., 0], 0), np.minimum(mv[..., 1], maximum)), axis=-1)
    value = np.stack((mv[..., 0]-.8*ss[..., 1], mv[..., 1]-.8*ss[..., 0]), axis=-1)
    cap = .2*base
    if np.any(maximum < cap):
        return {"status": "incompatible", "reason": "Vmax小于正确比较截断范围"}
    tail = epsilon*(maximum-cap)
    clipped_upper = np.minimum(value[..., 1], cap)+tail

    upper = betting_upper(clipped_upper.ravel(), (cap+tail).ravel())
    lower = -betting_upper(-value[..., 0].ravel(), (.8*maximum).ravel())
    denominator = -betting_upper(-np.maximum(ss[..., 0], 0).ravel(), np.zeros(ss.shape[0]*ss.shape[1]))
    return {"status": "pass" if upper < 0 and denominator > 0 else ("refuted" if lower > 0 and denominator > 0 else "undecided"),
            "upper_linear_contrast": upper, "lower_linear_contrast": lower,
            "denominator_lower": denominator, "ratio_threshold": .8, "independent_blocks": 20,
            "validation_tail_allowance": tail.tolist(), "delta": 1/360,
            "contrast": "E[V_mv] - 0.8 E[V_ss], deployed states including fallbacks"}


def _full_array(molecules, groups, get_value):
    rows, missing = [], []
    for molecule in molecules:
        row = []
        for group in range(groups):
            value = get_value(molecule, group)
            if value is None:
                missing.append(f"{molecule}/g{group}")
                row.append([np.nan, np.nan])
            else:
                row.append(value)
        rows.append(row)
    return (None if missing else np.asarray(rows, float)), missing


def _bias_result(intervals, envelope, method):
    if intervals is None:
        return _missing("缺少完整4×5组的n*条件自由能偏差集合")
    if not _scope_valid(envelope):
        return _missing("缺少所有可达状态的逐符号偏差范围证书")
    bounds = envelope.get("bias_signed_upper", {}).get(method)
    if bounds is None:
        return _missing("缺少16个符号向量×4分子的偏差上界")
    b = np.asarray(bounds, float)
    signs = np.asarray(list(itertools.product((-1, 1), repeat=4)))
    if b.shape != (16, 4) or not np.isfinite(b).all():
        return _missing("偏差范围必须是有限16×4全状态数组")
    intervals = np.array(intervals, copy=True)
    for m in range(4):
        lower = -np.min(b[signs[:, m] < 0, m])
        upper = np.min(b[signs[:, m] > 0, m])
        intervals[m, :, 0] = np.maximum(intervals[m, :, 0], lower)
        intervals[m, :, 1] = np.minimum(intervals[m, :, 1], upper)
    if np.any(intervals[..., 0] > intervals[..., 1]):
        return {"status": "incompatible", "reason": "条件偏差集合与全状态符号界不相交"}
    result = bias_gate(intervals, b)

    lower_candidates = []
    if b.shape == (16, 4):
        for i, sign in enumerate(signs):
            values = np.where(sign[:, None] > 0, intervals[..., 0], -intervals[..., 1])
            opposite = int(np.flatnonzero(np.all(signs == -sign, axis=1))[0])
            lower_candidates.append(-betting_upper(-values.ravel(), np.repeat(b[opposite], 5), Fraction(1, 360*16)))
        result["lower_mean_absolute_bias"] = max(0., max(lower_candidates))
        if result["lower_mean_absolute_bias"] > .05:
            result["status"] = "refuted"
    return result


def _diagnostic_summary(rows, molecules, groups):
    lookup = {(r["molecule"], r["group"], r["name"]): r for r in rows}
    names = sorted({r["name"] for r in rows})
    output = {}
    for name in names:
        selected = [lookup.get((m, g, name)) for m in molecules for g in range(groups)]
        baseline = [lookup.get((m, g, "ss")) for m in molecules for g in range(groups)]
        missing = [f"{m}/g{g}" for (m, g), row in zip(((m, g) for m in molecules for g in range(groups)), selected)
                   if row is None or row["risk"] is None]
        risk = float(np.mean([r["risk"] for r in selected])) if not missing else None
        free_risk = (float(np.mean([r["free_energy_risk"] for r in selected]))
                     if not missing and all(_number(r.get("free_energy_risk")) is not None for r in selected) else None)
        denominator = (float(np.mean([r["risk"] for r in baseline]))
                       if all(r is not None and r["risk"] is not None for r in baseline) else None)
        free_denominator = (float(np.mean([r["free_energy_risk"] for r in baseline]))
                            if all(r is not None and _number(r.get("free_energy_risk")) is not None for r in baseline) else None)
        output[name] = {"status": "point_available" if risk is not None else "undecided", "risk": risk,
                        "ratio_to_frozen_ss": risk/denominator if risk is not None and denominator is not None and denominator > 0 else None,
                        "free_energy_risk": free_risk,
                        "free_energy_risk_ratio_to_frozen_ss": free_risk/free_denominator if free_risk is not None and free_denominator is not None and free_denominator > 0 else None,
                        "missing_or_failed": missing, "production_arm": False, "adoption_filter": False,
                        "meaning": "所有冻结候选按同一独立参考评价；不与包含回退的主部署风险混用"}
    return output


def _constant_effect_result(record, molecular_result, config, molecule, method, endpoint):

    if not isinstance(record, (str, Path)):
        return _missing("missing_raw_constant_effect_result", endpoint=endpoint,
                        meaning="须提供certify-constants结果文件；手填d/v/B_D或pass标签不能放行")
    from .constant_effect import (constant_effect_artifact_identity, constant_effect_input_identity,
                                 load_constant_effect_request)
    try:
        source = resolve_path(config, record)
        value = json.loads(source.read_text(encoding="utf-8"))
        if (value.get("schema") != "corrective_fusion.constant-effect.result.v2"
                or value.get("producer") != "corrective_fusion.constant_effect.run_constant_effect_request"):
            return _missing("constant_effect_result_schema_or_producer_mismatch", endpoint=endpoint)
        binding = value.get("binding", {})
        if binding.get("method") != method or binding.get("endpoint") != endpoint:
            return _missing("constant_effect_method_or_endpoint_mismatch", endpoint=endpoint)
        request_path = Path(value["request_path"]).resolve()
        request = json.loads(request_path.read_text(encoding="utf-8"))
        if request.get("binding") != binding or request.get("quantity") != "population" or value.get("quantity") != "population":
            return _missing("constant_effect_request_binding_mismatch", endpoint=endpoint)
        identity = constant_effect_input_identity(binding["run_dir"])
        reference_identity = molecular_result.get("reference", {}).get("input_identity", {})
        if (value.get("input_identity") != identity or request.get("primitive_input_identity") != identity
                or identity.get("molecule") != molecule
                or identity.get("domain") != reference_identity.get("domain")
                or identity.get("flow") != reference_identity.get("flow_artifact")
                or identity.get("target_identity") != reference_identity.get("target_identity")
                or any(identity.get(key) is None for key in ("domain", "flow", "target_identity"))):
            return _missing("constant_effect_run_identity_mismatch", endpoint=endpoint)
        if value.get("calculation_input_identity") != constant_effect_artifact_identity(request_path):
            return _missing("constant_effect_raw_inputs_changed_or_unbound", endpoint=endpoint)
        expected_ids = [f"{molecule}/g{group}" for group in range(5)]
        entries = request.get("groups", [])
        if value.get("group_ids") != expected_ids or [row.get("group_id") for row in entries] != expected_ids:
            return _missing("constant_effect_group_ids_mismatch", endpoint=endpoint)
        groups = {group["group"]: group for group in molecular_result["groups"]}
        for index, entry in enumerate(entries):
            group = groups[index]
            stage = Path(binding["run_dir"]) / "stages"
            original_decision = json.loads((stage / f"g{index}-adoption.json").read_text(encoding="utf-8"))
            original_constants = json.loads((stage / f"g{index}-production-constants.json").read_text(encoding="utf-8"))
            if group.get("decision") != original_decision or group.get("production_constants") != original_constants:
                return _missing("constant_effect_panel_and_raw_group_mismatch", endpoint=endpoint, group=index)
            chosen = group["decision"]["baseline" if method == "ss" else "multiview"]
            candidate, actual = group["candidates"][chosen], entry["actual"]
            count = config["physical"]["production"] if endpoint == "equal_budget" else candidate.get("n_star")
            if (actual.get("name") != f"g{index}/{chosen}" or actual.get("alpha") != candidate.get("alpha")
                    or actual.get("quota_k") != candidate.get("k") or count is None or actual.get("n_star") != count):
                return _missing("constant_effect_frozen_state_mismatch", endpoint=endpoint, group=index)
        if value.get("rt") != config.get("rt_kcal_mol", .59616) or request.get("rt") != value.get("rt"):
            return _missing("constant_effect_temperature_mismatch", endpoint=endpoint)
        loaded, program, options = load_constant_effect_request(request_path)
        if (value.get("scope") == "controlled_verification"
                or any(group.partition.scope != "certified_continuous_partition" for group in loaded)
                or program.graph is not None):
            return _missing("constant_effect_scope_unresolved", endpoint=endpoint,
                            calculation_status=value.get("status"), calculation_reason=value.get("reason"))
        settings = config["physical"]
        menu = [settings["production"]] if endpoint == "equal_budget" else settings["n_star_menu"]
        if (program.endpoint != endpoint or list(program.menu) != menu
                or program.hf_queries_before_production != settings["calibration"] + settings["validation"]
                or program.maximum_production_queries != max(settings["production"], *settings["n_star_menu"])):
            return _missing("constant_effect_program_configuration_mismatch", endpoint=endpoint)
        uniform = program.compile(**options)
        if uniform.get("status") != "bounded":
            details = {key: uniform[key] for key in ("reason_category", "comparison_scope",
                "domain_status", "failure_reachability", "required_scope", "reachability")
                if key in uniform}
            if endpoint == "equal_precision":
                details.update(observed_nstar_status="all_frozen",
                               observed_nstar=[entry["actual"]["n_star"] for entry in entries])
            return _missing(uniform.get("reason", "constant_effect_program_unbounded"), endpoint=endpoint, **details)
        if (value.get("panel_consumable") is not True or value.get("complete_raw_calculation") is not True
                or value.get("inference_eligible") is not True
                or value.get("scope") != "formal_primitive_certificates"
                or value.get("uses_exported_summary_arrays") is not False
                or value.get("program_coverage") != "verified_structural_superset"
                or value.get("uniform_program") != uniform):
            return _missing("constant_effect_calculation_incomplete_or_not_formally_eligible", endpoint=endpoint,
                            calculation_status=value.get("status"), calculation_reason=value.get("reason"))
        d = np.asarray(value["computed_group_distances_upper"], float)
        v = np.asarray(value["computed_group_variances_lower"], float)
        bound = float(value["B_D"])
        reports = value["groups"]
        if (d.shape != (5,) or v.shape != (5,) or len(reports) != 5 or not np.isfinite(d).all()
                or not np.isfinite(v).all() or np.any(d < 0) or np.any(v < 0) or bound != uniform["B_D"]
                or any(row.get("actual_state") != entry["actual"]["name"]
                       or row.get("truncated_distance_upper") != di
                       or row.get("conditional_variance_lower") < vi
                       for row, entry, di, vi in zip(reports, entries, d, v))):
            return _missing("constant_effect_computed_arrays_or_group_reports_invalid", endpoint=endpoint)
        gate = (constant_variance_gate(d, v, bound) if np.all(v > 0)
                else _missing("primitive_partition_does_not_separate_positive_V0"))
        if gate["status"] != value.get("statistical_status") or gate["status"] != value.get("status"):
            return _missing("constant_effect_status_disagrees_with_computed_gate", endpoint=endpoint)
        return {**gate, "endpoint": endpoint, "result_path": str(source), "request_path": str(request_path),
                "inference_eligible": True, "raw_input_binding_verified": True,
                "kernel_recomputed": False, "independent_groups": 5}
    except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError) as error:
        return _missing("constant_effect_result_or_raw_input_invalid", endpoint=endpoint, detail=str(error))


def evaluate_panel(results: dict, config: dict, certificates=None):

    cert = _read_certificates(config, certificates)
    coverage_issues = _coverage_issues(cert)
    molecules, records, groups_index, summary, diagnostic_rows, failures = _collect(results, config)
    diagnostic_summary = _diagnostic_summary(diagnostic_rows, molecules, int(config["physical"]["groups"]))
    bindings = cert.get("input_bindings", {})
    invalid_bindings = []
    for molecule in molecules:
        identity = results.get(molecule, {}).get("reference", {}).get("input_identity")
        if (not isinstance(identity, dict) or "domain" not in identity or "flow_artifact" not in identity
                or identity.get("target_identity") is None
                or molecule not in bindings or bindings[molecule] != identity):
            invalid_bindings.append(molecule)
    if invalid_bindings:

        cert = {"constant_effect": cert.get("constant_effect", {})}
    settings = config["physical"]
    groups, batches = int(settings["groups"]), int(settings["production_batches"])
    formal_design = molecules == PAPER_MOLECULES and groups == 5 and batches == 4 and settings["production"] == 512
    gate_names = ("risk_ratio", "mse512_ratio", "population_mse_star", "free_energy_bias_star",
                  "expected_halfwidth", "constant_variance", "constant_variance_by_endpoint",
                  "equal_precision_cost", "constant_point_accuracy")
    gates = {}
    if not formal_design or failures:
        reason = "不是固定F1–F4、5组×4批、512点正式面板" if not formal_design else "完整面板含缺失/失败，不按成功条件推断"
        gates = {name: _missing(reason, missing=failures) for name in gate_names}
        return json_value({"status": "undecided", "point_summary": summary, "gates": gates,
                           "molecule_labels": {m: molecule_label(m) for m in molecules},
                           "diagnostics": diagnostic_rows, "diagnostic_summary": diagnostic_summary, "failures_retained": failures,
                           "formal_design": formal_design, "production_records": records,
                           "certificate_binding_missing_or_changed": invalid_bindings,
                           "certificate_coverage_issues": coverage_issues})
    risk, missing_risk, risk_issues = {}, {}, {}
    free_risk_intervals = {}
    mse512, mse_star, bias_star = {}, {}, {}
    for method in METHODS:
        def get_risk(m, g, a=method):
            group = groups_index[(m, g)]
            k = group["candidates"][group["decision"]["baseline" if a == "ss" else "multiview"]]["k"]
            value, reason = _risk_interval(results[m]["reference"], f"g{g}/{a}", k, with_reason=True)
            if reason is not None:
                risk_issues[f"{m}/g{g}/{a}"] = reason
            return value
        risk[method], missing_risk[method] = _full_array(molecules, groups, get_risk)
        free_risk_intervals[method], _ = _full_array(molecules, groups,
            lambda m, g, a=method: _risk_interval(results[m]["reference"], f"g{g}/{a}",
                groups_index[(m, g)]["candidates"][groups_index[(m, g)]["decision"]["baseline" if a == "ss" else "multiview"]]["k"],
                observable="free_energy", rt=float(config.get("rt_kcal_mol", .59616))))
        mse512[method], _ = _full_array(molecules, groups,
            lambda m, g, a=method: _conditional_interval(results[m]["reference"], f"g{g}/{a}", 512, "population_mse"))
        def star_interval(m, g, field, a=method):
            group = groups_index[(m, g)]
            candidate = group["candidates"][group["decision"]["baseline" if a == "ss" else "multiview"]]
            return _conditional_interval(results[m]["reference"], f"g{g}/{a}", candidate.get("n_star"), field)
        mse_star[method], _ = _full_array(molecules, groups, lambda m, g: star_interval(m, g, "population_mse"))
        bias_star[method], _ = _full_array(molecules, groups, lambda m, g: star_interval(m, g, "free_energy_bias"))
    risk_bounds = _risk_bounds(cert, molecules, groups)
    gates["risk_ratio"] = _risk_gate(risk, risk_bounds)
    envelope = cert.get("functional_bounds", {})
    valid_envelope = _scope_valid(envelope)
    contrast = None if any(mse512[a] is None for a in METHODS) else np.stack(
        (mse512["mv"][..., 0]-mse512["ss"][..., 1], mse512["mv"][..., 1]-mse512["ss"][..., 0]), axis=-1)
    gates["mse512_ratio"] = _linear_gate(contrast,
        _broadcast_bound(envelope.get("mse512_difference_lower") if valid_envelope else None, molecules, groups, default=-1.),
        _broadcast_bound(envelope.get("mse512_difference_upper") if valid_envelope else None, molecules, groups, default=1.),
        denominator=mse512["ss"])
    gates["population_mse_star"] = {}
    gates["free_energy_bias_star"] = {}
    for method in METHODS:
        values = envelope.get("mse_star_upper", {}).get(method) if valid_envelope else None
        gates["population_mse_star"][method] = _linear_gate(mse_star[method], np.zeros((4, 5)),
            _broadcast_bound(values, molecules, groups, default=1.), threshold=4e-4)
        gates["free_energy_bias_star"][method] = _bias_result(bias_star[method], envelope, method)
    by_key = {(r["molecule"], r["group"], r["batch"], r["method"]): r for r in records}
    gates["expected_halfwidth"], gates["constant_variance"] = {}, {}
    gates["constant_variance_by_endpoint"] = {endpoint: {} for endpoint in ("equal_budget", "equal_precision")}
    for molecule in molecules:
        gates["expected_halfwidth"][molecule], gates["constant_variance"][molecule] = {}, {}
        for endpoints in gates["constant_variance_by_endpoint"].values():
            endpoints[molecule] = {}
        for method in METHODS:
            halfwidths = [[by_key[(molecule, g, b, method)].get("halfwidth") for b in range(4)] for g in range(5)]
            upper = envelope.get("halfwidth_upper", {}).get(molecule, {}).get(method) if valid_envelope else None
            if upper is None or any(v is None for row in halfwidths for v in row):
                half_result = _missing("缺少有效部署半宽或覆盖全部可达分支的半宽上界")
            else:
                group_means = np.mean(np.asarray(halfwidths), axis=1)
                half_result = halfwidth_gate(group_means, float(upper))
                lower = -betting_upper(-group_means, np.zeros(5))
                half_result["lower_kcal_mol"] = lower
                if lower > .15:
                    half_result["status"] = "refuted"
            gates["expected_halfwidth"][molecule][method] = half_result
            constants = cert.get("constant_effect", {}).get(molecule, {}).get(method, {})
            for endpoint in ("equal_budget", "equal_precision"):
                record = constants.get(endpoint) if isinstance(constants, dict) else None
                gates["constant_variance_by_endpoint"][endpoint][molecule][method] = _constant_effect_result(
                    record, results[molecule], config, molecule, method, endpoint)
            gates["constant_variance"][molecule][method] = gates["constant_variance_by_endpoint"]["equal_precision"][molecule][method]
    bad_points = []
    for (molecule, group_id), group in groups_index.items():
        for role in ("calibration_constants", "production_constants"):
            bank = group.get(role, {})
            if not bank.get("point_gate"):
                bad_points.append(f"{molecule}/g{group_id}/{role}")
        if not group["decision"].get("constant_point_gate", True):
            bad_points.append(f"{molecule}/g{group_id}/validation_constants")
    gates["constant_point_accuracy"] = {"status": "pass" if not bad_points else "undecided",
                                         "missing": bad_points, "criterion": "冻结路径的区域log常数点误差≤.002"}
    def all_pass(value):
        if isinstance(value, dict) and "status" in value:
            return value["status"] == "pass"
        return isinstance(value, dict) and all(all_pass(v) for v in value.values())
    reference_compatible = not any("incompatible" in reason for reason in risk_issues.values())
    precision_confirmed = reference_compatible and all(all_pass(gates[key]) for key in (
        "population_mse_star", "free_energy_bias_star", "expected_halfwidth", "constant_variance", "constant_point_accuracy"))
    runtime = cert.get("runtime")
    cost_certificate = None
    if (_scope_valid(runtime, allowed_coverage_errors=(0., 1/720))
            and runtime.get("includes_shared_setup") is True and runtime.get("same_hardware") is True):
        expected_menu = settings.get("n_star_menu", [128,192,256,384,512,768,1024,1536,2048,3072,4096])
        if runtime.get("n_star_menu") == expected_menu and runtime.get("bank_prefixes") == settings.get("bank_prefixes"):
            cost_certificate = RunCertificate(float(runtime["baseline_lower_hours"]),
                tuple(runtime["baseline_upper_hours"]), tuple(runtime["positive_difference_second_moment_hours2"]),
                runtime.get("basis", runtime.get("provenance", "")), float(runtime.get("coverage_error", 0.)))
    differences = np.zeros((4, 5))
    cost_missing = []
    for i, molecule in enumerate(molecules):
        for group in range(5):
            pair = [[by_key[(molecule, group, batch, method)].get("wall_hours") for method in METHODS] for batch in range(4)]
            if any(v is None for row in pair for v in row):
                cost_missing.append(f"{molecule}/g{group}")
            else:
                pair = np.asarray(pair)
                differences[i, group] = np.mean(pair[:, 1]-pair[:, 0])
    gates["equal_precision_cost"] = (_missing("缺少完整配对冷启动费用或某个冻结n*未定", missing=cost_missing)
                                      if cost_missing else paired_cost_gate(differences, cost_certificate,
                                                                            precision_confirmed=precision_confirmed))
    status = "pass" if all(all_pass(gates[key]) for key in gate_names) else "undecided"
    return json_value({"status": status, "point_summary": summary, "gates": gates,
                       "molecule_labels": {m: molecule_label(m) for m in molecules},
                       "precision_confirmed": precision_confirmed, "diagnostics": diagnostic_rows,
                       "diagnostic_summary": diagnostic_summary,
                       "failures_retained": failures, "formal_design": True,
                       "production_records": records, "risk_missing": missing_risk,
                       "free_energy_risk_intervals": free_risk_intervals,
                       "free_energy_risk_interval_scope": "同一参考联合集合的逐分子/组外包；未新增主检验门",
                       "risk_interval_issues": risk_issues,
                       "reference_joint_consistency": "not_contradicted" if reference_compatible else "incompatible",
                       "certificate_binding_missing_or_changed": invalid_bindings,
                       "certificate_coverage_issues": coverage_issues,
                       "inference_units": {"molecules": 4, "independent_groups": 20,
                                           "production_batches_per_method": 80, "resample_molecules": False},
                       "error_allocation": {"constants": 1/360, "reference": 1/360, "final_AND_gates": 1/360,
                                             "physical_primary_family": 1/120},
                       "interpretation": "正式pass来自联合辅助集合和全路径证书；未通过上界不等于已证无收益，refuted仅由相应反向界给出"})


def reference_extension_candidates(results, inference, config):
    settings = config.get("physical", {})
    raw_prefixes = settings.get("reference_hf_prefixes")
    prefixes = [int(x) for x in raw_prefixes] if raw_prefixes is not None else [int(settings.get("reference_hf", 512))]
    if len(prefixes) <= 1:
        return {}
    gates = inference.get("gates", {})
    ref_dependent_undecided = (
        gates.get("risk_ratio", {}).get("status") == "undecided"
        or gates.get("mse512_ratio", {}).get("status") == "undecided"
        or any(gates.get("population_mse_star", {}).get(m, {}).get("status") == "undecided" for m in METHODS)
        or any(gates.get("free_energy_bias_star", {}).get(m, {}).get("status") == "undecided" for m in METHODS)
        or (gates.get("equal_precision_cost", {}).get("status") == "undecided"
            and not inference.get("precision_confirmed"))
    )
    if not ref_dependent_undecided:
        return {}
    candidates = {}
    molecules = tuple(item["id"] if isinstance(item, dict) else item for item in config.get("molecules", []))
    for molecule in molecules:
        ref = (results.get(molecule) or {}).get("reference")
        if not isinstance(ref, dict):
            continue
        if ref.get("main_control_failure") is not None:
            continue
        if ref.get("precision", {}).get("status") == "incompatible":
            continue
        issues = ref.get("issues", [])
        if any(issue == "missing_reference_range_certificate"
               or issue.startswith("reference_range_identity_mismatch")
               or issue in ("reference_target_identity_missing", "unallocated_reference_range_coverage_error")
               for issue in issues):
            continue
        current = int(ref.get("n_hf") or 0)
        if current < prefixes[-1]:
            next_prefix = next((p for p in prefixes if p > current), None)
            if next_prefix is not None:
                candidates[molecule] = next_prefix
    return candidates
