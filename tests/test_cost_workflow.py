import json

import numpy as np

from corrective_fusion.cost_workflow import bank_cost, compile_costs, hf_report_cost, schedule_replay
from corrective_fusion.physical.calibration import Candidate
from corrective_fusion.runtime import CostLedger, atomic_json


def candidates():
    return {"base": Candidate("base", np.empty(0)).to_dict(),
            "ss": Candidate("ss", np.zeros(130)).to_dict(),
            "mv": Candidate("mv", np.zeros(132), variant="mv").to_dict()}


def bank_trace(looks=3):
    records = []
    for look in range(looks):
        records.append(dict(proposals=16 * 2**look,
            counters=dict(generation=[dict(pair_start=0 if j == 0 else 8 * 2**(j - 1), pair_stop=8 * 2**j,
                                            generation_seconds=1.0, density_jacobian_seconds=0.5) for j in range(look + 1)],
                          source_events=[dict(source=0, actual_seconds=0.01, charged_seconds=2.0,
                                              pair_start=0, pair_stop=8, phase="certificate")]),
            certificate_seconds=dict(base=0.1, ss=0.2, mv=0.3),
            feature_events=[dict(pair_start=0, pair_stop=8 * 2**look, component="geometry", candidates=["ss", "mv"], seconds=0.4)],
            certificates={name: {"point_gate": True} for name in ("base", "ss", "mv")}))
    return dict(looks=records, method_stops={"ss": 0, "mv": looks - 1},
                timing_scope="algorithm_components_and_block_overheads",
                controls_seconds=dict(base=0.1, ss=0.2, mv=0.3, shared_feature_events=[]))


def hf_report():
    return {"batch_wall_seconds": 4.0, "queries": [
        {"query_id": "a", "wall_seconds": 4.0, "status": "completed", "reused": True,
         "attempts": [{"status": "failed", "wall_seconds": 1.0}, {"status": "completed", "wall_seconds": 3.0}]},
        {"query_id": "b", "wall_seconds": 1.0, "status": "completed", "reused": False,
         "attempts": [{"status": "completed", "wall_seconds": 1.0}]}]}


def test_worker_replay_retries_and_shared_hf_are_fully_charged_per_method():
    assert schedule_replay([4.0, 1.0, 3.0], 2)["seconds"] == 4.0
    result = hf_report_cost(hf_report(), 2, ["a", "b"])
    assert result["seconds"] == 4.0
    assert result["attempts"] == 3 and result["failed_attempts"] == 1
    assert result["cached_geometries_fully_charged"] == 1
    other_method = hf_report_cost(hf_report(), 2, ["a", "b"])
    assert other_method["seconds"] == result["seconds"]


def test_bank_uses_planning_prefix_and_cached_source_price_without_auxiliary_cost():
    trace = bank_trace()
    plans = {"base": {"calibration_look": 0}, "ss": {"calibration_look": 1}, "mv": {"calibration_look": 2}}
    ss = bank_cost(trace, candidates(), {"base", "ss"}, "ss", role="calibration", plans=plans)
    mv = bank_cost(trace, candidates(), {"base", "ss", "mv"}, "mv", role="calibration", plans=plans)
    assert ss["selected_look"] == 1 and mv["selected_look"] == 2
    assert ss["components"]["generation"] == 1.5
    assert ss["components"]["source_inference"] == 2.0
    assert mv["seconds"] > ss["seconds"]


def test_complete_cost_graph_retains_fallback_search_and_unresolved_endpoint(tmp_path):
    config = {"mode": "controlled_engineering_fixture", "physical": {"groups": 1, "production_batches": 1, "production": 2},
              "hf": {"workers": 2}}
    atomic_json(tmp_path / "run.json", {"config": {"config": config, "molecule": "F1"}})
    stages, folder = tmp_path / "stages", tmp_path / "g0"
    stages.mkdir()
    folder.mkdir()
    ledger = CostLedger(tmp_path / "events.sqlite")
    for stage, duration in (("g0-geometry-boxes", 1.0), ("g0-infrastructure", 2.0),
                            ("g0-calibration-queries", 5.0), ("g0-validation-queries", 6.0)):
        ledger.record(stage, "stage_span", duration)
    ledger.close()
    for role in ("calibration", "validation"):
        atomic_json(folder / f"{role}.json", {"hf": hf_report()})
    atomic_json(folder / "search_audit.json", {"timing_seconds": {"common": 1.0, "ss": 5.0, "mv": 7.0}})
    atomic_json(stages / "g0-freeze.json", {"candidates": candidates(),
        "plans": {name: {"calibration_look": 0} for name in candidates()},
        "planning_attempts": [{"candidate": name, "look": 0, "seconds": 0.1} for name in candidates()]})
    atomic_json(stages / "g0-adoption.json", {"baseline": "base", "multiview": "base",
                                              "timing_seconds": {"ss": 0.2, "mv": 0.3}})
    for role in ("calibration", "validation", "production"):
        atomic_json(stages / f"g0-{role}-constants.json", bank_trace(1))
    endpoint = {"status": "complete", "n": 2, "sampling_cost": [{"wall_seconds": 0.4, "accepted_prefix": 1}, {"wall_seconds": 0.6, "accepted_prefix": 1}],
                "hf_query_ids": ["a", "b"], "hf_workers": 2, "postprocess_seconds": 0.5, "extra_study_points": 0}
    atomic_json(stages / "g0-production-0.json", {"hf_report": hf_report(), "methods": {
        method: {"endpoints": {"equal_budget": endpoint,
                               "equal_precision": {"status": "undecided", "reason": "no_nstar_frozen_on_calibration"}}}
        for method in ("ss", "mv")}})
    result = compile_costs(tmp_path, {"status": "frozen", "purpose": "controlled_engineering_fixture", "process_seconds": 10.0}, config)
    assert len(result["deployments"]) == 4
    equal_budget = {r["method"]: r for r in result["deployments"] if r["endpoint"] == "equal_budget"}
    assert all(r["status"] == "reconstructed" for r in equal_budget.values())
    ss_search = next(c for c in equal_budget["ss"]["components"] if c["name"] == "candidate_search")
    mv_search = next(c for c in equal_budget["mv"]["components"] if c["name"] == "candidate_search")
    assert ss_search["seconds"] == 6 and mv_search["seconds"] == 13
    assert equal_budget["mv"]["cold_start_seconds"] > equal_budget["ss"]["cold_start_seconds"]
    assert result["summaries"]["ss"]["equal_precision"]["mean_cold_start_seconds"] is None
    assert result["research"]["recorded_stage_seconds"] == 14.0
    assert result["cost_gate"] == "undecided"


def test_allocated_analytic_times_and_missing_costs_are_not_zero():
    bad = {"purpose": "controlled_engineering_fixture", "queries": hf_report()["queries"],
           "per_query_time_status": "allocated_batch_average"}
    result = hf_report_cost(bad, 2)
    assert result["seconds"] is None and result["status"] == "unresolved"
    assert hf_report_cost({}, 2)["seconds"] is None
