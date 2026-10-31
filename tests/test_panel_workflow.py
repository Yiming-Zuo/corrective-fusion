from copy import deepcopy
from fractions import Fraction

import numpy as np
import pytest

from corrective_fusion.panel_workflow import evaluate_panel, _risk_interval, _risk_bounds
from corrective_fusion.physical.inference import stratified_free_energy_risk


@pytest.fixture
def constant_operator_fixture(monkeypatch):

    monkeypatch.setattr("corrective_fusion.panel_workflow._constant_effect_result",
        lambda record, result, config, molecule, method, endpoint:
            {"status": "pass", "endpoint": endpoint, "scope": "known_operator_test_only"})


def _ci(value):
    return {"low": value, "high": value, "status": "ok"}


def panel_fixture():

    molecules = [f"F{i}" for i in range(1, 5)]
    settings = {"groups": 5, "production_batches": 4, "production": 512,
                "n_star_menu": [128,192,256,384,512,768,1024,1536,2048,3072,4096],
                "bank_prefixes": [2**i for i in range(18, 23)]}
    config = {"mode": "paper", "molecules": [{"id": m} for m in molecules], "physical": settings}
    results = {}
    for molecule in molecules:
        labels, values = ["I/0", "I/1"], [1., 1.]
        auxiliary = {}
        groups, costs = [], []
        for group in range(5):
            for method, mismatch in (("ss", .1), ("mv", .02)):
                labels.extend([f"K/g{group}/{method}/0", f"K/g{group}/{method}/1"])
                values.extend([1+mismatch, 1+mismatch])
                auxiliary[f"g{group}/{method}"] = {
                    "512": {"population_mse": _ci(.0003 if method == "ss" else .0001),
                            "free_energy_bias": _ci(0.), "status": "ok"},
                    "128": {"population_mse": _ci(.0002 if method == "ss" else .0001),
                            "free_energy_bias": _ci(0.), "status": "ok"}}
            candidates = {name: {"name": name, "k": 4, "n_star": 128, "status": "ok"}
                          for name in ("base", "ss", "mv")}
            production = []
            for batch in range(4):
                methods = {}
                for method in ("ss", "mv"):
                    endpoints = {}
                    for endpoint, n, perturbation in (("equal_budget", 512, .01 if method == "ss" else .005),
                                                      ("equal_precision", 128, .007 if method == "ss" else .003)):
                        p = .5+(-1)**batch*perturbation
                        endpoints[endpoint] = {"status": "complete", "n": n,
                            "estimate": {"population": p, "free_energy": -.59616*np.log(p/(1-p))},
                            "interval": {"status": "ok", "half_width": .04}}
                        hours = (2.2 if method == "ss" else 2.4) if endpoint == "equal_budget" else (2. if method == "ss" else .5)
                        costs.append({"molecule": molecule, "group": group, "batch": batch, "method": method,
                                      "endpoint": endpoint, "status": "reconstructed", "cold_start_seconds": 3600*hours})
                    methods[method] = {"candidate": method, "quota_k": 4, "n_star": 128, "endpoints": endpoints}
                production.append({"status": "complete", "group": group, "batch": batch, "methods": methods})
            groups.append({"group": group, "candidates": candidates, "production": production,
                           "decision": {"baseline": "ss", "multiview": "mv", "constant_point_gate": True},
                           "production_constants": {"point_gate": True}, "calibration_constants": {"point_gate": True}})
        identity = {"domain": {"purpose": "known-operator-fixture", "molecule": molecule},
                    "flow_artifact": {"state_sha256": "known-fixture", "specification": {"dimension": 6}},
                    "target_identity": {"purpose": "known-operator-fixture", "rt_kcal_mol": .59616}}
        results[molecule] = {"molecule": molecule, "groups": groups,
            "deployment_costs": {"deployments": costs},
            "reference": {"status": "ok", "population": .5, "free_energy": 0.,
                "labels": labels, "integral_estimates": values,
                "integral_intervals": [_ci(v) for v in values],
                "conditional_auxiliary_intervals": auxiliary, "input_identity": identity}}
    scope = {"certificate_id": "known-operator-fixture", "provenance": "定义给出的全状态解析界，不是观测极值",
             "covers_all_reachable_states": True}
    certificates = {
        "input_bindings": {m: deepcopy(results[m]["reference"]["input_identity"]) for m in molecules},
        "risk_bounds": {**scope, "base_risk_upper": .03, "candidate_risk_upper": .04,
                        "validation_error_probability": 0.},
        "functional_bounds": {**scope, "mse512_difference_lower": -.0003, "mse512_difference_upper": .0001,
                              "mse_star_upper": {"ss": .0003, "mv": .0003},
                              "bias_signed_upper": {a: np.full((16, 4), .01).tolist() for a in ("ss", "mv")},
                              "halfwidth_upper": {m: {"ss": .05, "mv": .05} for m in molecules}},
        "constant_variance": {m: {a: {**scope, "distances_upper": [0.]*5,
                                        "variances_lower": [.0001]*5, "distance_bound": .000001}
                                    for a in ("ss", "mv")} for m in molecules},
        "runtime": {**scope, "baseline_lower_hours": 1., "baseline_upper_hours": [2.]*4,
                    "positive_difference_second_moment_hours2": [0.]*4,
                    "includes_shared_setup": True, "same_hardware": True,
                    "n_star_menu": settings["n_star_menu"], "bank_prefixes": settings["bank_prefixes"]},
    }
    return results, config, certificates


def test_full_raw_panel_uses_twenty_groups_and_can_pass_with_valid_certificates(constant_operator_fixture):
    results, config, certificates = panel_fixture()
    evaluated = evaluate_panel(results, config, certificates)
    assert evaluated["status"] == "pass"
    assert evaluated["precision_confirmed"]
    assert evaluated["gates"]["risk_ratio"]["independent_blocks"] == 20
    assert evaluated["gates"]["mse512_ratio"]["independent_blocks"] == 20
    point = evaluated["point_summary"]
    assert np.isclose(point["ratios"]["risk"], .2)
    assert np.isclose(point["ratios"]["mse512"], .25)
    assert np.isclose(point["ratios"]["equal_precision_cost"], .25)
    assert np.isclose(point["methods"]["ss"]["free_energy_risk"], .4*.59616**2)
    assert np.isclose(point["ratios"]["free_energy_risk"], .2)
    assert point["fixed_budget_cold_start_hours_point"]["mv"] > point["fixed_budget_cold_start_hours_point"]["ss"]


def test_point_improvement_without_certificates_never_becomes_formal_pass():
    results, config, _ = panel_fixture()
    evaluated = evaluate_panel(results, config)
    assert evaluated["point_summary"]["ratios"]["risk"] < .8
    assert evaluated["status"] == "undecided"
    assert evaluated["gates"]["risk_ratio"]["status"] == "undecided"
    assert evaluated["gates"]["equal_precision_cost"]["status"] == "undecided"
    assert len(evaluated["certificate_binding_missing_or_changed"]) == 4


def test_nstar_unresolved_preserves_valid_fixed_budget_endpoints():
    results, config, certificates = panel_fixture()
    for molecule in results.values():
        for group in molecule["groups"]:
            for candidate in group["candidates"].values():
                candidate["n_star"] = None
            for batch in group["production"]:
                for method in batch["methods"].values():
                    method["n_star"] = None
                    method["endpoints"]["equal_precision"] = {"status": "undecided", "reason": "no_nstar"}
    evaluated = evaluate_panel(results, config, certificates)
    assert evaluated["gates"]["risk_ratio"]["status"] == "pass"
    assert evaluated["gates"]["mse512_ratio"]["status"] == "pass"
    assert evaluated["point_summary"]["ratios"]["mse512"] < 1
    assert evaluated["point_summary"]["ratios"]["equal_precision_cost"] is None
    assert evaluated["status"] == "undecided"


def test_failure_is_retained_and_not_averaged_away():
    results, config, certificates = panel_fixture()
    results["F2"]["groups"][1]["production"][2]["status"] = "failed"
    evaluated = evaluate_panel(results, config, certificates)
    assert evaluated["point_summary"]["status"] == "undecided"
    assert len(evaluated["failures_retained"]) == 2
    assert evaluated["gates"]["risk_ratio"]["status"] == "undecided"


def test_reverse_bound_can_refute_the_mse_gain_and_changed_binding_blocks_custom_bounds():
    results, config, certificates = panel_fixture()
    for molecule in results.values():
        for group in range(5):
            molecule["reference"]["conditional_auxiliary_intervals"][f"g{group}/mv"]["512"]["population_mse"] = _ci(.003)
    certificates["functional_bounds"]["mse512_difference_lower"] = 0.
    certificates["functional_bounds"]["mse512_difference_upper"] = .004
    evaluated = evaluate_panel(results, config, certificates)
    assert evaluated["gates"]["mse512_ratio"]["status"] == "refuted"
    certificates["input_bindings"]["F1"]["flow_artifact"]["state_sha256"] = "different-flow"
    changed = evaluate_panel(results, config, certificates)
    assert changed["certificate_binding_missing_or_changed"] == ["F1"]
    assert changed["gates"]["risk_ratio"]["status"] == "undecided"


def test_frozen_diagnostic_risk_uses_frozen_ss_and_retains_failed_rows():
    results, config, certificates = panel_fixture()
    for molecule in results.values():
        for g, group in enumerate(molecule["groups"]):
            group["diagnostics"] = {"candidates": {}, "metadata": {}}
            for name, mismatch in (("ss", .1), ("zero_differences", .08)):
                group["diagnostics"]["candidates"][name] = {"k": 4, "status": "ok"}
                group["diagnostics"]["metadata"][name] = {"adoption_filter": False}
                for region in (0, 1):
                    molecule["reference"]["labels"].append(f"K/g{g}/diagnostic/{name}/{region}")
                    molecule["reference"]["integral_estimates"].append(1+mismatch)
                    molecule["reference"]["integral_intervals"].append(_ci(1+mismatch))
    evaluated = evaluate_panel(results, config, certificates)
    assert np.isclose(evaluated["diagnostic_summary"]["zero_differences"]["ratio_to_frozen_ss"], .8)
    assert np.isclose(evaluated["diagnostic_summary"]["zero_differences"]["free_energy_risk"], .32*.59616**2)
    assert np.isclose(evaluated["point_summary"]["ratios"]["risk"], .2)
    results["F4"]["groups"][2]["diagnostics"]["candidates"]["zero_differences"]["status"] = "unresolved"
    failed = evaluate_panel(results, config, certificates)
    summary = failed["diagnostic_summary"]["zero_differences"]
    assert summary["status"] == "undecided" and summary["risk"] is None
    assert summary["missing_or_failed"] == ["F4/g2"]
    assert failed["gates"]["risk_ratio"]["status"] == "pass"


def test_incompatible_second_moment_is_retained_as_an_issue_not_zero_risk():
    results, config, certificates = panel_fixture()
    reference = results["F1"]["reference"]
    for region in (0, 1):
        index = reference["labels"].index(f"K/g0/mv/{region}")
        reference["integral_intervals"][index] = _ci(.1)
    value, reason = _risk_interval(reference, "g0/mv", 4, with_reason=True)
    assert value is None and "incompatible_reference_second_moment" in reason
    evaluated = evaluate_panel(results, config, certificates)
    assert evaluated["gates"]["risk_ratio"]["status"] == "undecided"
    assert "incompatible_reference_second_moment" in evaluated["risk_interval_issues"]["F1/g0/mv"]
    assert evaluated["reference_joint_consistency"] == "incompatible"
    assert evaluated["gates"]["equal_precision_cost"]["status"] == "undecided"
    for region in (0, 1):
        index = reference["labels"].index(f"K/g0/mv/{region}")
        reference["integral_intervals"][index] = {"low": .8, "high": 1.2, "status": "ok"}
    interval = _risk_interval(reference, "g0/mv", 4)
    assert interval[0] == 0 and interval[1] > 0


def test_weight_range_compiles_finite_all_state_risk_bounds():
    molecules = tuple(f"F{i}" for i in range(1, 5))
    ranges = {m: {"certificate_id": "analytic-bound", "provenance": "known log-weight range",
                   "covers_all_reachable_states": True, "log_v_bounds": [[0., .2], [-.1, .2]]}
              for m in molecules}
    bounds = _risk_bounds({"weight_ranges": ranges}, molecules, 5)
    assert bounds["base_risk_upper"].shape == (4, 5)
    assert np.isfinite(bounds["candidate_risk_upper"]).all()
    assert np.all(bounds["candidate_risk_upper"] > bounds["base_risk_upper"])
    kappa = np.sinh(np.array([.2, .3])/2)**2
    expected = max(kappa[0]/(k/8)+kappa[1]/(1-k/8) for k in (1, 7))/16
    assert np.all(bounds["base_risk_upper"] >= expected)


def test_same_geometry_and_flow_cannot_reuse_another_hf_target_certificate():
    results, config, certificates = panel_fixture()
    certificates["input_bindings"]["F1"]["target_identity"]["rt_kcal_mol"] = .5
    evaluated = evaluate_panel(results, config, certificates)
    assert evaluated["certificate_binding_missing_or_changed"] == ["F1"]
    assert evaluated["gates"]["risk_ratio"]["status"] == "undecided"


def test_inline_runtime_certificate_uses_same_binding_and_gate_contract(constant_operator_fixture):
    results, config, certificates = panel_fixture()
    config["physical"]["runtime_certificate"] = certificates.pop("runtime")
    evaluated = evaluate_panel(results, config, certificates)
    assert evaluated["status"] == "pass"
    assert evaluated["gates"]["equal_precision_cost"]["status"] == "pass"


@pytest.mark.parametrize("kind", ["risk", "functional", "constant", "weight"])
def test_nonruntime_extra_statistical_error_is_not_added_without_allocation(kind):
    results, config, certificates = panel_fixture()
    if kind == "risk":
        certificates["risk_bounds"]["coverage_error"] = 1/720
    elif kind == "functional":
        certificates["functional_bounds"]["coverage_error"] = 1/720
    elif kind == "constant":
        certificates["constant_variance"]["F1"]["ss"]["coverage_error"] = 1/720
    else:
        scope = certificates.pop("risk_bounds")
        certificates["weight_ranges"] = {m: {**scope, "log_v_bounds": [[0., .2], [0., .2]],
                                               "coverage_error": 1/720} for m in results}
    evaluated = evaluate_panel(results, config, certificates)
    assert evaluated["status"] == "undecided"
    assert evaluated["certificate_coverage_issues"]
    assert all(row["used"] is False for row in evaluated["certificate_coverage_issues"])


def test_runtime_preserves_its_allocated_statistical_error_branch(constant_operator_fixture):
    results, config, certificates = panel_fixture()
    certificates["runtime"]["coverage_error"] = 1/720
    evaluated = evaluate_panel(results, config, certificates)
    assert evaluated["gates"]["equal_precision_cost"]["threshold"] == 720
    assert evaluated["status"] == "pass"
    assert not evaluated["certificate_coverage_issues"]


def test_free_energy_risk_uses_rt_squared_and_keeps_negative_empirical_moments():
    I, K, quota = np.array([2., 3.]), np.array([5., 12.]), .25
    expected = .9**2*((5/4-1)/.25+(12/9-1)/.75)
    assert np.isclose(stratified_free_energy_risk(I, K, quota, .9), expected)
    assert stratified_free_energy_risk([1., 1.], [.8, .8], .5) < 0
    results, config, certificates = panel_fixture()
    config["rt_kcal_mol"] = .9
    for molecule in results:
        results[molecule]["reference"]["input_identity"]["target_identity"]["rt_kcal_mol"] = .9
        certificates["input_bindings"][molecule]["target_identity"]["rt_kcal_mol"] = .9
    evaluated = evaluate_panel(results, config, certificates)
    assert np.isclose(evaluated["point_summary"]["methods"]["ss"]["free_energy_risk"], .4*.9**2)
    assert np.isclose(evaluated["point_summary"]["methods"]["ss"]["risk"], .025)
    interval = evaluated["free_energy_risk_intervals"]["ss"][0][0]
    exact = Fraction.from_float(.9)**2*4*(Fraction.from_float(1.1)-1)
    assert Fraction.from_float(interval[0]) <= exact <= Fraction.from_float(interval[1])


def test_partial_batch_keeps_healthy_method_and_shorter_complete_endpoint():
    results, config, certificates = panel_fixture()
    batch = results["F1"]["groups"][0]["production"][0]
    batch["status"] = "partially_failed"
    batch["methods"]["mv"]["endpoints"]["equal_budget"] = {
        "status": "failed", "reason": "HF_failure_in_study_points_after_frozen_nstar"}
    evaluated = evaluate_panel(results, config, certificates)
    by_endpoint = evaluated["point_summary"]["by_endpoint"]
    assert by_endpoint["equal_budget"]["ss"]["status"] == "point_estimates_complete"
    assert by_endpoint["equal_budget"]["mv"]["status"] == "undecided"
    assert by_endpoint["equal_budget"]["mv"]["complete_records"] == 79
    assert by_endpoint["equal_precision"]["ss"]["status"] == "point_estimates_complete"
    assert by_endpoint["equal_precision"]["mv"]["status"] == "point_estimates_complete"
    row = next(row for row in evaluated["production_records"]
               if row["molecule"] == "F1" and row["group"] == row["batch"] == 0 and row["method"] == "mv")
    assert row["pstar"] is not None and row.get("p512") is None
    assert row["wall_hours"] is not None and row["budget_wall_hours"] is None
    assert evaluated["status"] == "undecided"


def test_failed_longer_nstar_does_not_delete_complete_512_points():
    results, config, certificates = panel_fixture()
    group = results["F1"]["groups"][0]
    group["candidates"]["ss"]["n_star"] = 1024
    for batch in group["production"]:
        batch["methods"]["ss"]["n_star"] = 1024
        batch["methods"]["ss"]["endpoints"]["equal_precision"] = {"status": "failed", "reason": "failure_after_512_prefix"}
        batch["status"] = "partially_failed"
    evaluated = evaluate_panel(results, config, certificates)
    assert evaluated["point_summary"]["by_endpoint"]["equal_budget"]["ss"]["status"] == "point_estimates_complete"
    assert evaluated["point_summary"]["by_endpoint"]["equal_precision"]["ss"]["status"] == "undecided"
    assert evaluated["point_summary"]["by_endpoint"]["equal_precision"]["mv"]["status"] == "point_estimates_complete"
    assert evaluated["gates"]["mse512_ratio"]["status"] == "pass"
    assert evaluated["gates"]["equal_precision_cost"]["status"] == "undecided"
