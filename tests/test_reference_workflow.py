import json
from pathlib import Path

import numpy as np
import pytest
import torch
import mpmath as mp

from corrective_fusion.examples import AnalyticSystem
from corrective_fusion.physical.calibration import Candidate
from corrective_fusion.queries import QueryRunner
from corrective_fusion.reference_workflow import (run_reference, _density_arrays, _states, _outer_mean,
                                      _kernel_specifications, _auxiliary_bounds, _iv_interval,
                                      _component_budget, _read_ranges, _reference_precision,
                                      _range_identity_issues, _population_integral_enclosure,
                                      _sum_mass, _kernel_bound, enrich_reference_risks)
from fractions import Fraction
from corrective_fusion.physical.statistics import Interval
from corrective_fusion.runtime import CostLedger, RunError
from corrective_fusion.sampling import BoxSplineFlow, FlowConfig, FrozenBase


@pytest.fixture(autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def fixture(tmp_path):
    system = AnalyticSystem()
    d = system.domain
    flow = BoxSplineFlow(d.lower, d.upper, d.periodic, FlowConfig(layers=2, hidden=8, bins=4))
    base = FrozenBase(flow, d)
    ledger = CostLedger(tmp_path / "events.sqlite")
    queries = QueryRunner(d, system.source_adapters, system.hf, system.source_adapters[3],
                          tmp_path / "queries", ledger, rt=system.rt)
    queries.target_identity = {"purpose": "controlled_engineering_fixture", "rt_kcal_mol": system.rt,
                               "target_coefficients": system.target_coefficients.tolist()}
    queries.hf_values(d.reference_y[None], role="calibration", establish_anchor=True)
    candidate = Candidate("base", np.empty(0), k=4)
    state = {"id": "g0/ss", "candidate": candidate, "features_fn": lambda y: np.empty((len(y), 0)),
             "constant": {"estimates": [.5, .5], "intervals": [{"low": .5, "high": .5}, {"low": .5, "high": .5}]}}
    settings = {"reference_hf": 16, "reference_cheap": 32, "reference_pilot": 8,
                "reference_constant_points": 64, "reference_chunk_size": 16,
                "reference_laplace_node_count": 4, "reference_laplace_min": 1e-3,
                "reference_laplace_max": 30, "production": 16, "reference_ranges": None}
    return system, base, ledger, queries, state, settings


def test_reference_queries_are_real_nested_independent_and_resumable(tmp_path):
    system, base, ledger, queries, state, settings = fixture(tmp_path)
    out = tmp_path / "reference"
    result = run_reference(base, [state], queries, out, settings, 815, base_mass=state["constant"])
    assert result["n_hf"] == 16 and result["n_cheap"] == 32 and result["pilot_hf"] == 8
    assert queries.usage["hf_requests"] == 1 + 8 + 16
    assert queries.usage["control_requests"] == 8 + 32
    assert result["status"] == "unresolved"
    assert "missing_reference_range_certificate" in result["issues"]
    assert result["pilot_reused"] is False
    assert 0 < result["population"] < 1
    pilot = np.load(out / "pilot/chunk-000000000.npz")
    first = np.load(out / "main/chunk-000000000.npz")
    second = np.load(out / "main/chunk-000000016.npz")
    assert "hf_log_f" in first and "hf_log_f" not in second
    assert not np.any(np.all(pilot["y"][:, None] == first["y"][None], axis=-1))
    assert first["source_u"].shape == (16, 4)
    assert first["tilt"].shape == (16, 1)
    assert np.allclose(first["hf_kcal_mol"], system.energy(first["y"]))
    frozen = json.loads((out / "frozen_pilot.json").read_text())
    assert frozen["laplace"]["frozen_before_reference"]
    assert len(frozen["kernel_specs"]) == 48
    assert len(list((out / "laplace_kernels").glob("*.npz"))) == 48
    auxiliary = result["conditional_auxiliary_point"]["g0/ss"]["16"]
    assert auxiliary["population_mse"] >= 0
    assert np.isfinite(auxiliary["free_energy_bias"])
    risks = result["stratified_risks"]["g0/ss"]
    I, K = np.asarray(result["integral_estimates"][:2]), np.asarray(result["integral_estimates"][2:4])
    expected = queries.rt**2*np.sum((K/I/I-1)/.5)
    assert np.isclose(risks["free_energy"]["point"], expected, rtol=1e-14)
    assert risks["quantities"]["free_energy"] == "N Var(DeltaF_hat)"
    usage = dict(queries.usage)
    again = run_reference(base, [state], queries, out, settings, 815, base_mass=state["constant"])
    assert again == result
    assert usage == queries.usage
    ledger.close()


def test_hf_failure_resumes_same_persisted_reference_geometry(tmp_path, monkeypatch):
    _, base, ledger, queries, state, settings = fixture(tmp_path)
    original = queries.hf_values
    failed = []

    def injected(y, *, role, **kwargs):
        if role == "reference/hf" and not failed:
            failed.append(y.copy())
            raise RuntimeError("injected HF failure")
        if role == "reference/hf" and len(failed) == 1:
            assert np.array_equal(y, failed[0])
            failed.append(y.copy())
        return original(y, role=role, **kwargs)

    monkeypatch.setattr(queries, "hf_values", injected)
    with pytest.raises(RuntimeError, match="injected"):
        run_reference(base, [state], queries, tmp_path / "ref", settings, 64, base_mass=state["constant"])
    saved = np.load(tmp_path / "ref/main/chunk-000000000.npz")
    assert np.array_equal(saved["y"], failed[0])
    result = run_reference(base, [state], queries, tmp_path / "ref", settings, 64, base_mass=state["constant"])
    assert result["n_hf"] == 16 and len(failed) == 2
    assert queries.usage["hf_requests"] == 25
    altered = dict(settings, reference_hf=24)
    with pytest.raises(RunError, match="冻结"):
        run_reference(base, [state], queries, tmp_path / "ref", altered, 64, base_mass=state["constant"])
    inputs_path = tmp_path / "ref/inputs.json"
    saved_inputs = json.loads(inputs_path.read_text())
    assert saved_inputs["reference_mixture"] == {"base": 0.75, "adopted": 0.25}
    saved_inputs.pop("reference_mixture")
    inputs_path.write_text(json.dumps(saved_inputs))
    with pytest.raises(RunError, match="冻结"):
        run_reference(base, [state], queries, tmp_path / "ref", settings, 64, base_mass=state["constant"])
    ledger.close()


def test_unknown_normalizers_are_propagated_through_every_density(tmp_path):
    _, base, ledger, _, state, _ = fixture(tmp_path)
    state["constant"] = {"estimate": [.5, .5], "bounds": [[.3, .7], [.4, .6]]}
    states = _states([state])
    y = base.sample_pre(32, np.random.default_rng(55))
    data = {"region": base.domain.region(y), "log_pre": base.log_pre(y), "tilt": np.zeros((32, 1))}
    b = {"estimate": 1., "bounds": [.8, 1.]}
    point = _density_arrays(base, data, states, states, b)
    lower = _density_arrays(base, data, states, states, b, "lower")
    upper = _density_arrays(base, data, states, states, b, "upper")
    assert np.all(lower[0] <= point[0]) and np.all(upper[0] >= point[0])
    assert np.any(lower[1] != upper[1])
    ci = _outer_mean(np.array([.1, .2, .15]), np.array([.3, .5, .4]), (0., 1.), .05)
    exact = _outer_mean(np.array([.2, .3, .25]), np.array([.2, .3, .25]), (0., 1.), .05)
    assert ci.low <= exact.low and ci.high >= exact.high
    ledger.close()


def test_reference_range_branch_keeps_valid_but_imprecise_result_unresolved(tmp_path):
    system, base, ledger, queries, state, settings = fixture(tmp_path)
    queries.control_values(system.domain.reference_y[None], role="control_anchor_test")
    cert = system.certificates()
    fmax = np.exp(cert["log_f_bounds"]["global"][1] + queries.anchor["hf_kcal_mol"]/queries.rt)
    hmax = np.exp(cert["log_jacobian_bounds"][1] + np.abs(system.source_coefficients[3]).sum()
                  + queries.anchor["control_kcal_mol"]/queries.rt)
    scale = np.nextafter(200.0 / 3.0, np.inf)
    gu = scale*np.exp(base.log_volume)*fmax
    hu = scale*np.exp(base.log_volume)*hmax
    settings["reference_ranges"] = {
        "certificate_id": "analytic-fixture-range", "provenance": "解析三角/平方能量界、J界和0.75*qpre>=.015/volume",
        "domain": system.domain.record, "flow_artifact": base.flow.artifact_identity(),
        "target_identity": queries.target_identity,
        "reference_mixture": {"base": 0.75, "adopted": 0.25},
        "energy_anchor_kcal_mol": queries.anchor["hf_kcal_mol"],
        "control_energy_anchor_kcal_mol": queries.anchor["control_kcal_mol"],
        "labels": ["I/0", "I/1", "K/g0/ss/0", "K/g0/ss/1"],
        "g": [[0, gu], [0, gu], [0, (4/3)*gu*gu], [0, (4/3)*gu*gu]],
        "h": [[0, hu], [0, hu], [0, (4/3)*hu*hu], [0, (4/3)*hu*hu]],
    }
    result = run_reference(base, [state], queries, tmp_path / "certified", settings, 815, base_mass=state["constant"])
    assert set(result["density_constants"].keys()) == {"base"}
    assert "wide" not in json.loads((tmp_path / "certified/mass_set.json").read_text())
    assert result["integral_intervals"] is not None
    assert result["status"] == "unresolved"
    assert result["precision"]["fallback_passed"] is False
    population_ci = result["precision"]["population_interval"]
    assert 0 <= population_ci["low"] <= population_ci["high"] <= 1
    assert "reference_precision_unresolved" in result["issues"]
    truth = system.reference()
    factor = np.exp(queries.anchor["hf_kcal_mol"]/queries.rt)
    for j, key in enumerate(("I_C", "I_O")):
        interval = result["integral_intervals"][j]
        assert interval["low"] < truth[key]*factor < interval["high"]
    assert result["conditional_auxiliary_intervals"]["g0/ss"]["16"]["status"] == "unresolved"
    ledger.close()


def test_kernel_enclosures_include_deterministic_ratio_and_log_moments():
    candidate = Candidate("base", np.empty(0), k=1)
    state = _states([{"id": "g0/ss", "candidate": candidate, "features_fn": lambda y: np.empty((len(y), 0)),
                      "constant": [.5, .5]}])[0]
    frozen = {"mse_nodes": np.geomspace(1e-6, 20, 80).tolist(),
              "log_nodes": np.geomspace(1e-5, 100, 80).tolist(), "regional_scales": [2., 3.],
              "endpoints": {"g0/ss": [8]}}
    specs = _kernel_specifications([state], frozen)
    intervals = []
    old = mp.iv.prec
    try:
        mp.iv.prec = 128
        for spec in specs:
            value = mp.iv.mpf(2 if spec["region"] == 0 else 3)
            argument = mp.iv.mpf(spec["t"])/(spec["n_region"]*mp.iv.mpf(spec["scale"]))
            intervals.append(_iv_interval(value**spec["order"]*mp.iv.exp(-argument*value)))
    finally:
        mp.iv.prec = old
    result = _auxiliary_bounds([state], [state], frozen, specs, intervals, [Interval(2, 2), Interval(3, 3)],
                                {"log_v_bounds": [[np.log(4), np.log(4)], [np.log(6), np.log(6)]]}, .59616)["g0/ss"]["8"]
    assert result["population_mse"].low == 0
    assert result["population_mse"].high < 1e-8
    assert result["free_energy_bias"].low <= 0 <= result["free_energy_bias"].high
    assert result["status"] == "ok"


@pytest.mark.parametrize("mode", ["explicit", "pilot_failure", "main_failure"])
def test_reference_importance_fallback_never_imputes_failed_controls(tmp_path, monkeypatch, mode):
    _, base, ledger, queries, state, settings = fixture(tmp_path)
    original = queries.control_values
    failed = []
    if mode == "explicit":
        settings["reference_mode"] = "importance"

    def control(y, *, role):
        if mode == "explicit":
            pytest.fail("显式ordinary IS不应查询控制势")
        trigger = role.startswith("reference_pilot") if mode == "pilot_failure" else role == "reference/control"
        if trigger:
            failed.append(role)
            raise RuntimeError("injected control failure")
        return original(y, role=role)

    monkeypatch.setattr(queries, "control_values", control)
    result = run_reference(base, [state], queries, tmp_path / "fallback", settings, 63, base_mass=state["constant"])
    assert result["n_hf"] == 16 and queries.usage["hf_requests"] == 25
    assert result["n_cheap"] == 0 and result["reference_draws"] == 16
    raw = np.load(tmp_path / "fallback/raw_integrands.npz")
    assert "cheap" not in raw
    if mode == "main_failure":
        assert result["frozen_mode"] == "nested_control_variate"
        assert result["analysis_mode"] == "direct_importance_diagnostic"
        assert result["fixed_coefficient_protocol_completed"] is False
        assert result["integral_intervals"] is None
    else:
        assert result["frozen_mode"] == "importance"
        assert np.all(raw["coefficients"] == 0)
        assert result["fixed_coefficient_protocol_completed"] is True
    if mode != "explicit":
        assert len(failed) == 1
    ledger.close()


def test_global_component_budget_and_absolute_anchor_translation(tmp_path):
    _, base, ledger, queries, state, _ = fixture(tmp_path)
    queries.control_values(base.domain.reference_y[None], role="control_anchor_test")
    frozen = {"mse_nodes": [1, 2, 3, 4], "log_nodes": [1, 2, 3, 4]}
    total, upper = _component_budget({"groups": 5, "ablation_variants": ["a", "b"]}, 10, 25, frozen, 42)
    assert total == upper and total > 4*42
    with pytest.raises(ValueError, match="全局"):
        _component_budget({"reference_total_components": 42}, 10, 25, frozen, 42)
    ranges = {"certificate_id": "absolute-test", "provenance": "analytic absolute bounds",
              "absolute_energy_zero": True, "log_v_bounds": [[-4, 2], [-3, 3]],
              "control_log_v_bounds": [[-5, 2], [-2, 3]]}
    translated = _read_ranges({"reference_ranges": ranges}, _states([state]), queries)
    for key, anchor in (("log_v_bounds", "hf_kcal_mol"), ("control_log_v_bounds", "control_kcal_mol")):
        shift = queries.anchor[anchor]/queries.rt
        for original, changed in zip(ranges[key], translated[key]):
            assert changed[0] <= original[0]+shift <= original[1]+shift <= changed[1]
    assert ranges["log_v_bounds"][0] == [-4, 2]
    with mp.workdps(100):
        expected_i0 = (mp.mpf(4) / mp.mpf(3)) * mp.exp(mp.mpf(translated["log_v_bounds"][0][1]))
        assert mp.mpf(translated["g"][0][1]) >= expected_i0
        assert mp.mpf(translated["g"][0][1]) < mp.mpf("1.0001") * expected_i0
    ledger.close()


def test_reference_incompatible_variance_and_hf_identity_are_not_silently_repaired(tmp_path):
    _, base, ledger, queries, state, _ = fixture(tmp_path)
    result = _reference_precision(np.array([.5, .5, .1, .1]),
        [Interval(.5, .5), Interval(.5, .5), Interval(.1, .1), Interval(.1, .1)],
        _states([state]), {}, 16, queries.rt)
    assert result["status"] == "incompatible"
    assert "incompatible_reference_second_moment" in result["reason"]
    ranges = {"domain": base.domain.record, "flow_artifact": base.flow.artifact_identity(),
              "target_identity": dict(queries.target_identity, rt_kcal_mol=.5),
              "energy_anchor_kcal_mol": queries.anchor["hf_kcal_mol"], "log_v_bounds": [[0., 1.], [0., 1.]]}
    issues = _range_identity_issues(ranges, base, queries, ["I/0", "I/1"], use_control=False)
    assert "reference_range_identity_mismatch:target_identity" in issues
    assert "reference_range_identity_mismatch:reference_mixture" not in issues
    direct_base = {"domain": base.domain.record, "flow_artifact": base.flow.artifact_identity(),
                   "target_identity": queries.target_identity,
                   "energy_anchor_kcal_mol": queries.anchor["hf_kcal_mol"],
                   "labels": ["I/0", "I/1"], "g": [[0., 1.], [0., 1.]]}
    assert "reference_range_identity_mismatch:reference_mixture" in _range_identity_issues(
        direct_base, base, queries, ["I/0", "I/1"], use_control=False)
    old_mix = dict(direct_base, reference_mixture={"base": 0.5, "adopted": 0.25, "wide": 0.25})
    assert "reference_range_identity_mismatch:reference_mixture" in _range_identity_issues(
        old_mix, base, queries, ["I/0", "I/1"], use_control=False)
    new_mix = dict(direct_base, reference_mixture={"base": 0.75, "adopted": 0.25})
    assert _range_identity_issues(new_mix, base, queries, ["I/0", "I/1"], use_control=False) == []
    ledger.close()


@pytest.mark.parametrize("low,high", [(2., 1.), (0., 1.), (-1., 2.), (1., np.inf), (np.nan, 2.)])
def test_invalid_laplace_nodes_fail_before_pilot_queries(tmp_path, low, high):
    _, base, ledger, queries, state, settings = fixture(tmp_path)
    settings.update(reference_laplace_min=low, reference_laplace_max=high)
    before = queries.usage["hf_requests"]
    with pytest.raises(ValueError, match="节点"):
        run_reference(base, [state], queries, tmp_path / "bad-nodes", settings, 1, base_mass=state["constant"])
    assert queries.usage["hf_requests"] == before
    assert queries.usage["control_requests"] == 0
    ledger.close()


def test_negative_laplace_end_remainder_is_incompatible_not_zero():
    with pytest.raises(ValueError, match="incompatible_laplace_end_remainder"):
        _population_integral_enclosure([.1, 10.], [Interval(0, 0), Interval(0, 0)],
            [Interval(0, 0), Interval(0, 0)], [Interval(1, 1), Interval(.1, .1)],
            [Interval(-2, -2), Interval(-.01, -.01)], .5)


def test_normalizer_sum_and_kernel_cap_are_outward_for_binary64_inputs():
    mass = _sum_mass({"estimate": [.1, .2], "bounds": [[.1, .15], [.2, .25]]})
    low = Fraction.from_float(.1)+Fraction.from_float(.2)
    high = Fraction.from_float(.15)+Fraction.from_float(.25)
    assert Fraction.from_float(mass["bounds"][0]) <= low
    assert Fraction.from_float(mass["bounds"][1]) >= high
    candidate = Candidate("base", np.empty(0), k=4)
    state = _states([{"id": "s", "candidate": candidate, "features_fn": None, "constant": [1., 1.]}])[0]
    spec = {"region": 0, "order": 3, "t": .1, "scale": .1, "n_region": 13}
    with mp.workdps(100):
        s = mp.mpf(.1)/(13*mp.mpf(.1))
        exact = 8*(3/(mp.e*s))**3
        assert mp.mpf(_kernel_bound(spec, 1, state)) >= exact
        assert mp.mpf(_kernel_bound(spec, 1, state, [[0., np.log(100)], [0., np.log(100)]])) >= exact


def test_reference_extra_range_coverage_error_is_not_free(tmp_path):
    _, base, ledger, queries, _, _ = fixture(tmp_path)
    ranges = {"domain": base.domain.record, "flow_artifact": base.flow.artifact_identity(),
              "target_identity": queries.target_identity, "energy_anchor_kcal_mol": queries.anchor["hf_kcal_mol"],
              "log_v_bounds": [[0., 1.], [0., 1.]], "coverage_error": 1/720}
    issues = _range_identity_issues(ranges, base, queries, [], use_control=False)
    assert issues == ["unallocated_reference_range_coverage_error"]
    ledger.close()


def test_cached_reference_can_gain_free_energy_risk_without_new_queries():
    reference = {"labels": ["I/0", "I/1", "K/g0/ss/0", "K/g0/ss/1"],
                 "integral_estimates": [1., 1., 1.1, 1.1], "integral_intervals": None,
                 "n_hf": 512, "n_cheap": 262144}
    enriched = enrich_reference_risks(reference, {"g0/ss": 4}, .9)
    assert "stratified_risks" not in reference
    assert enriched["n_hf"] == 512 and enriched["n_cheap"] == 262144
    assert enriched["integral_estimates"] == reference["integral_estimates"]
    assert np.isclose(enriched["stratified_risks"]["g0/ss"]["free_energy"]["point"], .4*.9**2)
    with pytest.raises(ValueError, match="整数"):
        enrich_reference_risks(reference, {"g0/ss": 4.5}, .9)


def test_sequential_reference_prefixes_split_error_budget_and_extend_in_place(tmp_path, monkeypatch):
    import corrective_fusion.reference_workflow as ref_mod
    from corrective_fusion.panel_workflow import reference_extension_candidates

    # Case 1: missing range certificate stops immediately at look 1 without wasting extra HF calls
    case1_dir = tmp_path / "case1"
    case1_dir.mkdir()
    system, base, ledger, queries, state, settings = fixture(case1_dir)
    settings.update(reference_hf=8, reference_hf_prefixes=[8, 16, 24, 32],
                    reference_cheap=64, reference_chunk_size=16)
    res_missing = run_reference(base, [state], queries, case1_dir / "ref", settings, 815, base_mass=state["constant"])
    assert res_missing["n_hf"] == 8
    assert res_missing["planned_looks"] == 4
    assert res_missing["selected_look"] == 1
    assert res_missing["stopping_reason"] == "missing_or_invalid_range_certificate"
    assert np.isclose(res_missing["allocation_per_bound"], (1 / 360) / (4 * 3 * res_missing["total_components"]))
    assert queries.usage["hf_requests"] == 1 + 8 + 8
    assert queries.usage["control_requests"] == 8 + 64
    ledger.close()

    # Case 2: valid direct g/h range certificate sequentially extends 8 -> 16 -> 24 -> 32 in place
    case2_dir = tmp_path / "case2"
    case2_dir.mkdir()
    system2, base2, ledger2, queries2, state2, settings2 = fixture(case2_dir)
    queries2.control_values(system2.domain.reference_y[None], role="control_anchor_test")
    cert = system2.certificates()
    fmax = np.exp(cert["log_f_bounds"]["global"][1] + queries2.anchor["hf_kcal_mol"] / queries2.rt)
    hmax = np.exp(cert["log_jacobian_bounds"][1] + np.abs(system2.source_coefficients[3]).sum()
                  + queries2.anchor["control_kcal_mol"] / queries2.rt)
    scale = np.nextafter(200.0 / 3.0, np.inf)
    gu = scale * np.exp(base2.log_volume) * fmax
    hu = scale * np.exp(base2.log_volume) * hmax
    ranges_cfg = {
        "certificate_id": "analytic-seq-range",
        "provenance": "解析界与0.75*q0+0.25*qbar下界",
        "domain": system2.domain.record, "flow_artifact": base2.flow.artifact_identity(),
        "target_identity": queries2.target_identity,
        "reference_mixture": {"base": 0.75, "adopted": 0.25},
        "energy_anchor_kcal_mol": queries2.anchor["hf_kcal_mol"],
        "control_energy_anchor_kcal_mol": queries2.anchor["control_kcal_mol"],
        "labels": ["I/0", "I/1", "K/g0/ss/0", "K/g0/ss/1"],
        "g": [[0, gu], [0, gu], [0, (4 / 3) * gu * gu], [0, (4 / 3) * gu * gu]],
        "h": [[0, hu], [0, hu], [0, (4 / 3) * hu * hu], [0, (4 / 3) * hu * hu]],
    }
    settings2.update(
        reference_hf=8, reference_hf_prefixes=[8, 16, 24, 32],
        reference_cheap=64, reference_chunk_size=16,
        reference_ranges=ranges_cfg,
    )
    out2 = case2_dir / "ref"
    res_seq = run_reference(base2, [state2], queries2, out2, settings2, 815, base_mass=state2["constant"])
    assert res_seq["n_hf"] == 32
    assert res_seq["planned_looks"] == 4
    assert res_seq["selected_look"] == 4
    assert res_seq["stopping_reason"] == "max_planned_looks_exhausted"
    assert [row["n_hf"] for row in res_seq["look_history"]] == [8, 16, 24, 32]
    assert np.isclose(res_seq["allocation_per_bound"], (1 / 360) / (4 * 3 * res_seq["total_components"]))
    assert queries2.usage["hf_requests"] == 1 + 8 + 32
    assert queries2.usage["control_requests"] == 1 + 8 + 64
    usage_after = dict(queries2.usage)
    again = run_reference(base2, [state2], queries2, out2, settings2, 815, base_mass=state2["constant"])
    assert again == res_seq and queries2.usage == usage_after
    ledger2.close()

    # Case 3: early precision stop at look 1, then in-place min_hf_points=16 continuation reusing prefix & cheap pool
    case3_dir = tmp_path / "case3"
    case3_dir.mkdir()
    system3, base3, ledger3, queries3, state3, settings3 = fixture(case3_dir)
    queries3.control_values(system3.domain.reference_y[None], role="control_anchor_test")
    ranges_cfg3 = dict(
        ranges_cfg,
        domain=system3.domain.record, flow_artifact=base3.flow.artifact_identity(),
        target_identity=queries3.target_identity,
        energy_anchor_kcal_mol=queries3.anchor["hf_kcal_mol"],
        control_energy_anchor_kcal_mol=queries3.anchor["control_kcal_mol"],
    )
    settings3.update(
        reference_hf=8, reference_hf_prefixes=[8, 16, 24, 32],
        reference_cheap=64, reference_chunk_size=16,
        reference_ranges=ranges_cfg3,
    )
    monkeypatch.setattr(ref_mod, "_reference_precision", lambda *a, **kw: {
        "status": "ok", "fallback_passed": True, "checks": {}, "population_interval": {"low": 0.49, "high": 0.51},
    })
    monkeypatch.setattr(ref_mod, "_auxiliary_bounds", lambda states, *a, **kw: {
        s.identifier: {"16": {"population_mse": Interval(0.0, 1e-6), "free_energy_bias": Interval(-1e-3, 1e-3), "status": "ok"}}
        for s in states
    })
    out3 = case3_dir / "ref"
    look1 = run_reference(base3, [state3], queries3, out3, settings3, 815, base_mass=state3["constant"])
    assert look1["n_hf"] == 8 and look1["selected_look"] == 1 and look1["stopping_reason"] == "precision_met"
    assert queries3.usage["hf_requests"] == 1 + 8 + 8
    assert queries3.usage["control_requests"] == 1 + 8 + 64
    chunk0_before = np.load(out3 / "main/chunk-000000000.npz")["y"].copy()
    look2 = run_reference(base3, [state3], queries3, out3, settings3, 815, base_mass=state3["constant"], min_hf_points=16)
    assert look2["n_hf"] == 16 and look2["selected_look"] == 2 and look2["stopping_reason"] == "precision_met"
    assert [row["n_hf"] for row in look2["look_history"]] == [8, 16]
    assert queries3.usage["hf_requests"] == 1 + 8 + 16
    assert queries3.usage["control_requests"] == 1 + 8 + 64
    assert np.array_equal(np.load(out3 / "main/chunk-000000000.npz")["y"], chunk0_before)
    ledger3.close()

    # Case 4: panel-level extension candidate selection respects stopping & error guards
    panel_cfg = {"molecules": ["F1", "F2", "F3", "F4"],
                 "physical": {"reference_hf": 512, "reference_hf_prefixes": [512, 1024, 1536, 2048]}}
    panel_results = {
        "F1": {"reference": {"n_hf": 512, "issues": [], "precision": {"status": "ok"}, "main_control_failure": None}},
        "F2": {"reference": {"n_hf": 1024, "issues": ["missing_reference_range_certificate"], "precision": {"status": "unresolved"}, "main_control_failure": None}},
        "F3": {"reference": {"n_hf": 2048, "issues": [], "precision": {"status": "unresolved"}, "main_control_failure": None}},
        "F4": {"reference": {"n_hf": 512, "issues": [], "precision": {"status": "incompatible"}, "main_control_failure": None}},
    }
    undecided_inf = {"gates": {"risk_ratio": {"status": "undecided"}}, "precision_confirmed": False}
    assert reference_extension_candidates(panel_results, undecided_inf, panel_cfg) == {"F1": 1024}
    decided_inf = {"gates": {"risk_ratio": {"status": "pass"}, "mse512_ratio": {"status": "pass"},
                             "population_mse_star": {"ss": {"status": "pass"}, "mv": {"status": "pass"}},
                             "free_energy_bias_star": {"ss": {"status": "pass"}, "mv": {"status": "pass"}},
                             "equal_precision_cost": {"status": "pass"}}, "precision_confirmed": True}
    assert reference_extension_candidates(panel_results, decided_inf, panel_cfg) == {}
