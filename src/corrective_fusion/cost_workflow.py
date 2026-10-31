from __future__ import annotations

import json
import math
from pathlib import Path
import sqlite3

import numpy as np

from .physical.calibration import Candidate
from .runtime import atomic_json
from .molecules import molecule_label


def _load(path, default=None):
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else default


def _seconds(value):
    if value is None:
        return None
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError("成本必须为实际测得的有限非负时长")
    return value


def component(name, seconds, *, status="measured", evidence=None, reason=None, **extra):
    seconds = _seconds(seconds)
    return dict(name=name, seconds=seconds, status=status if seconds is not None else "unresolved",
                evidence=evidence, reason=reason, **extra)


def schedule_replay(durations, workers):

    if not isinstance(workers, int) or workers < 1:
        raise ValueError("并发额度必须是固定正整数")
    finish = np.zeros(workers)
    assignments = []
    for index, raw in enumerate(durations):
        duration = _seconds(raw)
        if duration is None:
            raise ValueError("调度不能用缺失单点时间代替零")
        worker = int(np.argmin(finish))
        start = float(finish[worker])
        finish[worker] += duration
        assignments.append(dict(job=index, worker=worker, start_seconds=start, end_seconds=float(finish[worker])))
    return dict(seconds=float(finish.max(initial=0.0)), workers=workers, jobs=len(assignments),
                assignments=assignments, basis="reconstructed_fixed_worker_schedule")


def hf_report_cost(report, workers, query_ids=None):
    if not report or "queries" not in report:
        return component("hf", None, reason="missing_per_geometry_hf_report")
    rows = report["queries"]
    by_id = {row["query_id"]: row for row in rows}
    if len(by_id) != len(rows):
        raise ValueError("HF 报告重复 query_id；重复请求与独立计算必须分开记录")
    wanted = list(by_id) if query_ids is None else list(dict.fromkeys(query_ids))
    if any(key not in by_id for key in wanted):
        return component("hf", None, reason="prefix_contains_geometry_without_hf_timing")
    if report.get("per_query_time_status") == "allocated_batch_average":
        return component("hf", None, reason="batch_average_is_not_measured_query_time")
    selected = [by_id[key] for key in wanted]
    if report.get("purpose") == "controlled_engineering_fixture" and report.get("per_query_time_status") != "measured_individually":
        return component("hf", None, reason="legacy_analytic_report_has_no_individual_timing")
    durations, failed_attempts, attempts, reused = [], 0, 0, 0
    for row in selected:
        attempt_rows = row.get("attempts", [])
        if attempt_rows:
            duration = sum(_seconds(attempt["wall_seconds"]) for attempt in attempt_rows)
            if not math.isclose(duration, float(row["wall_seconds"]), rel_tol=1e-9, abs_tol=1e-9):
                raise ValueError("HF 单点总时长与全部重试之和不一致")
            attempts += len(attempt_rows)
            failed_attempts += sum(attempt.get("status") != "completed" for attempt in attempt_rows)
        else:
            duration = _seconds(row.get("wall_seconds"))
            if duration is None:
                return component("hf", None, reason="missing_query_duration")
            attempts += 1
            failed_attempts += int(row.get("status") != "completed")
        durations.append(duration)
        reused += int(bool(row.get("reused")))
    if workers is None:
        return component("hf", None, reason="fixed_worker_count_not_recorded",
                         process_seconds=sum(durations), attempts=attempts)
    replay = schedule_replay(durations, workers)
    return component("hf", replay["seconds"], status="reconstructed", evidence="per_geometry_attempts",
                     workers=workers, unique_geometries=len(selected), requests=len(query_ids) if query_ids is not None else len(rows),
                     process_seconds=sum(durations), attempts=attempts, failed_attempts=failed_attempts,
                     failed_queries=sum(row.get("status") != "completed" for row in selected),
                     cached_geometries_fully_charged=reused, schedule=replay["assignments"])


def _ledger(directory):
    path = Path(directory) / "events.sqlite"
    if not path.exists():
        return []
    with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as connection:
        rows = connection.execute("SELECT rowid,id,stage,kind,started_at,wall_seconds,cpu_seconds,gpu_seconds,success,details FROM events ORDER BY rowid").fetchall()
    keys = ("rowid", "id", "stage", "kind", "recorded_at", "wall_seconds", "cpu_seconds", "gpu_seconds", "success", "details")
    events = [dict(zip(keys, row)) for row in rows]
    for event in events:
        event["details"] = json.loads(event["details"])
    return events


def _stage_events(events, name):
    return [event for event in events if event["kind"] == "stage_span" and event["stage"] == name]


def _children(events, span):
    previous = max((event["rowid"] for event in events
                    if event["kind"] == "stage_span" and event["rowid"] < span["rowid"]), default=0)

    return [event for event in events if previous < event["rowid"] < span["rowid"] and event["kind"] != "stage_span"]


def _source_adjustment(children):
    requests = [event for event in children if event["kind"] == "source_cache_request"]
    inference = [event for event in children if event["kind"] == "source_inference"]
    if not requests and inference:
        return None, "source_cache_request_accounting_missing"
    requested = sum(_seconds(event["details"]["requested_source_seconds"]) for event in requests)
    executed = sum(_seconds(event["details"]["executed_source_seconds"]) for event in requests)
    return requested - executed, None


def stage_cost(events, name, *, source_cache=True, hf_report=None, workers=None):
    spans = _stage_events(events, name)
    if not spans:
        return component(name, None, reason="stage_span_missing")
    seconds = sum(_seconds(span["wall_seconds"]) for span in spans)
    failed = sum(not span["success"] for span in spans)
    successful = [span for span in spans if span["success"]]
    if not successful:
        return component(name, None, reason="stage_not_completed", observed_attempt_seconds=seconds, failed_attempts=failed)
    selected = successful[-1]
    children = _children(events, selected)
    if source_cache:
        adjustment, reason = _source_adjustment(children)
        if reason:
            return component(name, None, reason=reason, observed_attempt_seconds=seconds, failed_attempts=failed)
        if failed and adjustment > 1e-12:
            return component(name, None, reason="interrupted_stage_cache_ownership_unresolved",
                             observed_attempt_seconds=seconds, failed_attempts=failed,
                             cache_charge_adjustment=adjustment)
        seconds += adjustment
    hf = None
    if hf_report is not None:
        hf = hf_report_cost(hf_report, workers)
        if hf["seconds"] is None or "batch_wall_seconds" not in hf_report:
            return component(name, None, reason=hf["reason"] or "hf_batch_time_missing",
                             observed_attempt_seconds=seconds, failed_attempts=failed, hf=hf)
        if failed and any(row.get("reused") for row in hf_report.get("queries", [])):
            return component(name, None, reason="interrupted_hf_stage_cache_ownership_unresolved",
                             observed_attempt_seconds=seconds, failed_attempts=failed, hf=hf)
        seconds += hf["seconds"] - _seconds(hf_report["batch_wall_seconds"])
    if seconds < -1e-8:
        raise ValueError("重放替换导致负阶段时长，计时范围不一致")
    return component(name, max(0.0, seconds), status="reconstructed", evidence=[span["id"] for span in spans],
                     failed_attempts=failed, stage_attempts=len(spans), hf=hf,
                     scope="stage_span contains children; replaced cached source and HF schedule, not added twice")


def bank_cost(bank, candidates, required, method, *, role, plans=None, look_override=None):
    required = set(required)
    if not bank or not bank.get("looks"):
        return component(f"{role}_constants", None, reason="constant_bank_trace_missing")
    last = len(bank["looks"]) - 1
    if look_override is not None:
        stop = int(look_override)
    elif role == "calibration":
        indices = [plans.get(name, {}).get("calibration_look") for name in required] if plans is not None else []
        stop = max(indices) if indices and all(index is not None for index in indices) else last
    else:
        stop = bank.get("method_stops", {}).get(method)
        stop = last if stop is None else int(stop)
    if not 0 <= stop <= last:
        raise ValueError("常数停止前缀不在实际执行的查看记录内")
    selected = bank["looks"][stop]
    required_sources = set()
    for name in required:
        if name not in candidates:
            return component(f"{role}_constants", None, reason=f"missing_candidate:{name}")
        candidate = candidates[name]
        candidate = candidate if isinstance(candidate, Candidate) else Candidate.from_dict(candidate)
        required_sources.update(candidate.required_sources())
    groups = {"generation": 0.0, "source_inference": 0.0, "controls": 0.0,
              "feature_and_positive_rows": 0.0, "certificate_inversion": 0.0, "overhead": 0.0}
    missing = []
    if bank.get("timing_scope") != "algorithm_components_and_block_overheads":
        missing.append("bank_timing_scope_incomplete")
    first_pairs = bank["looks"][0]["proposals"] // 2
    for event in selected.get("counters", {}).get("generation", []):
        if role == "calibration" and event["pair_stop"] <= first_pairs:
            continue
        if "generation_seconds" not in event or "density_jacobian_seconds" not in event:
            missing.append("bank_generation_timing_missing")
            continue
        groups["generation"] += _seconds(event["generation_seconds"]) + _seconds(event["density_jacobian_seconds"])
        if "artifact_write_seconds" in event:
            groups["overhead"] += _seconds(event["artifact_write_seconds"])
    for event in selected.get("counters", {}).get("source_events", []):
        if role == "calibration" and event.get("phase") in ("dictionary", "optimization"):
            continue
        if event.get("source") not in required_sources:
            continue
        if "charged_seconds" not in event:
            missing.append("bank_source_cache_charge_missing")
            continue
        groups["source_inference"] += _seconds(event["charged_seconds"])
    controls = bank.get("controls_seconds", {})
    if "common_overhead_seconds" in controls:
        groups["overhead"] += _seconds(controls["common_overhead_seconds"])
    for name in required:
        if name not in controls:
            missing.append(f"controls_timing_missing:{name}")
        else:
            groups["controls"] += _seconds(controls[name])
    features = list(controls.get("shared_feature_events", [])) + list(selected.get("feature_events", []))
    for event in features:
        if required.intersection(event.get("candidates", [])):
            groups["feature_and_positive_rows"] += _seconds(event["seconds"])
    for record in bank["looks"][:stop + 1]:
        for name in required:
            if name not in record.get("certificate_seconds", {}):
                missing.append(f"certificate_timing_missing:{name}")
            else:
                groups["certificate_inversion"] += _seconds(record["certificate_seconds"][name])
        for event in record.get("overhead_events", []):
            if not event.get("candidates") or required.intersection(event["candidates"]):
                groups["overhead"] += _seconds(event["seconds"])
    return component(f"{role}_constants", None if missing else sum(groups.values()),
                     status="reconstructed", evidence=f"bank look {stop}", reason=";".join(sorted(set(missing))) or None,
                     known_component_seconds=sum(groups.values()), components=groups, selected_look=stop,
                     proposals=selected["proposals"], candidates=sorted(required),
                     stopping_rule="first point-and-sample-size prefix" if role == "calibration" else "own candidate point gate",
                     timing_scope=bank.get("timing_scope"), parent_span_added=False)


def _setup_cost(report):
    if report is None:
        return component("shared_sampler_and_preparation", None, reason="setup_report_missing")
    if isinstance(report, (str, Path)):
        report = _load(report)
    if report.get("status") != "frozen":
        return component("shared_sampler_and_preparation", None, reason="sampler_not_frozen")
    total = report.get("cold_start_wall_seconds", report.get("process_seconds"))
    if total is None:
        return component("shared_sampler_and_preparation", None, reason="setup_initialization_scope_unresolved",
                         measured_training_seconds=report.get("counters", {}).get("wall_seconds"),
                         known_component_seconds=report.get("counters", {}).get("wall_seconds", 0.0))
    components = {"flow_command": _seconds(total)}
    preparation = report.get("preparation")
    if preparation is None and report.get("purpose") != "controlled_engineering_fixture":
        return component("shared_sampler_and_preparation", None, reason="molecular_preparation_cost_missing",
                         known_component_seconds=sum(components.values()), components=components)
    if preparation is not None:
        preparation_seconds = preparation.get("process_seconds", preparation.get("wall_seconds"))
        if preparation_seconds is None:
            return component("shared_sampler_and_preparation", None, reason="preparation_whole_process_time_missing",
                             known_component_seconds=sum(components.values()), components=components)
        components["preparation"] = _seconds(preparation_seconds)
    return component("shared_sampler_and_preparation", sum(components.values()), evidence="setup report", components=components,
                     charged_full_per_deployment=True, amortized=False)


def _planning_cost(frozen, required, stop):
    events = frozen.get("planning_attempts") if frozen else None
    if events is None:
        return component("sample_size_planning", None, reason="per_candidate_planning_timing_missing")
    selected = [event for event in events if event["candidate"] in required and event.get("look", 0) <= stop]
    return component("sample_size_planning", sum(_seconds(event["seconds"]) for event in selected),
                     evidence="per-candidate planning attempts", attempts=len(selected))


def _validation_cost(decision, method, required):
    timing = decision.get("timing_seconds", {}) if decision else {}
    if method in timing:
        return component("validation_inference", timing[method], evidence="measured method validation graph")
    if "common" in timing and "per_candidate" in timing and "decision" in timing:
        if any(name not in timing["per_candidate"] for name in required) or method not in timing["decision"]:
            return component("validation_inference", None, reason="validation_timing_incomplete")
        seconds = _seconds(timing["common"]) + sum(_seconds(timing["per_candidate"][name]) for name in required)
        seconds += _seconds(timing["decision"][method])
        return component("validation_inference", seconds, evidence="common and per-candidate validation components")
    return component("validation_inference", None, reason="method_validation_graph_timing_missing")


def _research_summary(events, setup):
    resources = {}
    source_points, member_points, hf_ids = {}, {}, set()
    for event in events:
        if event["kind"] == "stage_span":
            continue
        entry = resources.setdefault(event["kind"], dict(events=0, wall_seconds_sum=0.0, cpu_seconds=0.0,
                                                        gpu_device_seconds=0.0, failures=0))
        entry["events"] += 1
        entry["wall_seconds_sum"] += _seconds(event["wall_seconds"])
        entry["cpu_seconds"] += _seconds(event["cpu_seconds"])
        entry["gpu_device_seconds"] += _seconds(event["gpu_seconds"])
        entry["failures"] += int(not event["success"])
        if event["kind"] == "source_inference":
            source = str(event["details"]["source"])
            points = int(event["details"]["points"])
            source_points[source] = source_points.get(source, 0) + points
            member_points[source] = member_points.get(source, 0) + points * int(event["details"].get("members_per_point", 1))
        if event["kind"] == "hf" and event["details"].get("query_id"):
            hf_ids.add(event["details"]["query_id"])
    spans = [event for event in events if event["kind"] == "stage_span"]
    return dict(resource_events=resources, recorded_stage_seconds=sum(_seconds(e["wall_seconds"]) for e in spans),
                stage_attempts=len(spans), failed_stage_attempts=sum(not e["success"] for e in spans),
                source_points_executed=source_points, source_member_points_executed=member_points,
                hf_unique_geometry_ids_recorded=len(hf_ids),
                setup=setup, stage_spans_include_resource_children=True,
                interpretation="stage时长与资源子事件分列，二者不相加；共享研究事件不按方法重复计算")


def compile_costs(directory, setup_report=None, settings=None):

    directory = Path(directory)
    run = _load(directory / "run.json", {})
    binding = run.get("config", {})
    config = dict(binding.get("config", {}))
    if settings is not None:
        if "physical" in settings:
            config.update(settings)
        else:
            config["physical"] = dict(settings)
    physical = config.get("physical", {})
    molecule = binding.get("molecule", directory.name)
    workers = config.get("hf", {}).get("workers")
    if workers is None and config.get("mode") == "controlled_engineering_fixture":
        workers = 1
    events, setup = _ledger(directory), _setup_cost(setup_report)
    groups = int(physical.get("groups", 0))
    batches = int(physical.get("production_batches", 0))
    if groups < 1 or batches < 1:
        raise ValueError("必须提供完整固定组数与生产批数，不能只汇总成功目录")
    records = []
    for group in range(groups):
        prefix, folder = f"g{group}", directory / f"g{group}"
        frozen = _load(directory / "stages" / f"{prefix}-freeze.json", {})
        candidates, plans = frozen.get("candidates", {}), frozen.get("plans", {})
        decision = _load(directory / "stages" / f"{prefix}-adoption.json", {})
        search = _load(folder / "search_audit.json", {})
        banks = {role: _load(directory / "stages" / f"{prefix}-{role}-constants.json", {})
                 for role in ("calibration", "validation", "production")}
        query_costs = []
        for role in ("calibration", "validation"):
            metadata = _load(folder / f"{role}.json", {})
            query_costs.append(stage_cost(events, f"{prefix}-{role}-queries", hf_report=metadata.get("hf"), workers=workers)
                           if metadata.get("hf") else component(f"{role}_queries", None, reason="query_report_missing"))
        common = [setup, stage_cost(events, f"{prefix}-geometry-boxes", source_cache=False),
                  stage_cost(events, f"{prefix}-infrastructure"), *query_costs]
        for method in ("ss", "mv"):
            required = {"base", "ss"} | ({"mv"} if method == "mv" else set())
            timing = search.get("timing_seconds", {})
            search_keys = ("common", "ss") if method == "ss" else ("common", "ss", "mv")
            search_part = (component("candidate_search", sum(_seconds(timing[key]) for key in search_keys),
                                     evidence="search_audit.timing_seconds", searches=list(search_keys),
                                     fallback_search_paid=True, reused_seconds=search.get("reused_fit_seconds", {}))
                           if all(key in timing for key in search_keys)
                           else component("candidate_search", None, reason="complete_method_search_timing_missing"))
            cal_part = bank_cost(banks["calibration"], candidates, required, method, role="calibration", plans=plans)
            val_part = bank_cost(banks["validation"], candidates, required, method, role="validation")
            deployed_name = decision.get("baseline" if method == "ss" else "multiview")
            prod_part = bank_cost(banks["production"], candidates, {deployed_name}, method, role="production") if deployed_name else component("production_constants", None, reason="deployed_state_missing")
            fixed = common + [search_part, cal_part, _planning_cost(frozen, required, cal_part.get("selected_look", 0)),
                              val_part, _validation_cost(decision, method, required), prod_part]
            for batch in range(batches):
                production = _load(directory / "stages" / f"{prefix}-production-{batch}.json", {})
                method_output = production.get("methods", {}).get(method, {})
                for endpoint in ("equal_budget", "equal_precision"):
                    observation = method_output.get("endpoints", {}).get(endpoint, {})
                    parts = list(fixed)
                    if observation.get("status") != "complete":
                        parts.append(component("production", None, reason=observation.get("reason", "production_batch_failed_or_missing")))
                    else:
                        samples = observation.get("sampling_cost")
                        valid_sample_trace = samples and all("accepted_prefix" in row for row in samples) and sum(row["accepted_prefix"] for row in samples) == observation.get("n")
                        parts.append(component("production_sampling", sum(_seconds(row["wall_seconds"]) for row in samples),
                                               evidence="actual accepted-prefix proposal traces", region_costs=samples)
                                     if valid_sample_trace else component("production_sampling", None, reason="prefix_sampler_trace_missing_or_wrong_count"))
                        if observation.get("hf_query_ids") is not None and len(observation["hf_query_ids"]) == observation.get("n"):
                            hf = hf_report_cost(production.get("hf_report"), observation.get("hf_workers", workers),
                                                observation["hf_query_ids"])
                        else:
                            hf = component("hf", None, reason="prefix_hf_identity_missing",
                                           legacy_replay_seconds=observation.get("hf_schedule_replay_seconds"))
                        hf["name"] = "production_hf"
                        parts.append(hf)
                        parts.append(component("production_postprocessing", observation.get("postprocess_seconds"),
                                               evidence="actual endpoint density/integral/interval timing",
                                               reason=None if observation.get("postprocess_seconds") is not None else "endpoint_postprocessing_time_missing"))
                    missing = [{"component": part["name"], "reason": part.get("reason")} for part in parts if part["seconds"] is None]
                    known = sum(part["seconds"] if part["seconds"] is not None else part.get("known_component_seconds", 0.0)
                                for part in parts)
                    records.append(dict(molecule=molecule, molecule_label=molecule_label(molecule), group=group, batch=batch, method=method, endpoint=endpoint,
                                        n=observation.get("n"), candidate=deployed_name, components=parts,
                                        cold_start_seconds=None if missing else known, accounted_seconds=known,
                                        status="unresolved" if missing else "reconstructed",
                                        missing=missing, extra_study_points=observation.get("extra_study_points"),
                                        observed_joint_production_attempts=[
                                            {key: event[key] for key in ("id", "wall_seconds", "success")}
                                            for event in _stage_events(events, f"{prefix}-production-{batch}")],
                                        setup_charged_in_full=True, shared_cv_charged_in_full=True,
                                        fallback_does_not_refund_paid_search=True,
                                        timing_basis="fixed hardware/worker schedule reconstructed from measured events; not observed standalone",
                                        comparability_status="runtime_certificate_required", cost_gate="undecided"))
    summaries = {}
    for method in ("ss", "mv"):
        summaries[method] = {}
        for endpoint in ("equal_budget", "equal_precision"):
            rows = [r for r in records if r["method"] == method and r["endpoint"] == endpoint]
            complete = all(r["cold_start_seconds"] is not None for r in rows)
            summaries[method][endpoint] = dict(expected_groups=groups, batches_per_group=batches,
                completed_records=sum(r["cold_start_seconds"] is not None for r in rows), total_records=len(rows),
                mean_cold_start_seconds=float(np.mean([r["cold_start_seconds"] for r in rows])) if complete else None,
                status="reconstructed" if complete else "unresolved", failure_records_retained=True)
    result = dict(schema=1, molecule=molecule, molecule_label=molecule_label(molecule), deployments=records, summaries=summaries,
                  research=_research_summary(events, setup),
                  hardware_configuration={key: config.get(key) for key in ("device", "threads", "hf")},
                  comparability_status="runtime_certificate_required", cost_gate="undecided",
                  cost_gate_reason="完整期望费用比还需覆盖所有可达运行分支的证书以及双方独立物理精度验收")
    atomic_json(directory / "costs.json", result)
    return result
