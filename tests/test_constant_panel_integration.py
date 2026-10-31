from copy import deepcopy
import json

import numpy as np
import pytest

from corrective_fusion.constant_effect import (constant_effect_input_identity, prepare_constant_effect_request,
                                   run_constant_effect_request)
from corrective_fusion.panel_workflow import _constant_effect_result, _read_certificates, evaluate_panel
from test_constant_effect import write_runtime_interface_fixture
from test_panel_workflow import panel_fixture


def raw_constant_result_fixture(tmp_path, *, endpoint="equal_budget", controlled=False):
    run, primitive, chosen, candidates = write_runtime_interface_fixture(tmp_path)
    manifest = json.loads((run / "run.json").read_text())
    context = manifest["config"]
    context.update(domain={"fixture": "continuous-uniform-cells"}, flow={"fixture": "uniform"},
                   target_identity={"fixture": "piecewise-constant-known-target"})
    context["config"]["limits"]["max_rejection_proposals"] = None
    (run / "run.json").write_text(json.dumps(manifest))
    partition = json.loads(primitive.read_text())
    partition["partition"]["scope"] = "exact_controlled_measure" if controlled else "certified_continuous_partition"
    partition["partition"]["features"] = {}
    partition["input_identity"] = constant_effect_input_identity(run)
    partition["program_failure_certificate"] = {
        "certificate_id": "known-total-oracle", "maximum_hf_queries": 5000,
        "per_query_hf_failure_upper": 0., "numerical_failure_upper": 0.}
    primitive.write_text(json.dumps(partition))
    prepared = prepare_constant_effect_request(run, primitive, "mv", endpoint=endpoint)
    path = tmp_path / "constant-effect.json"
    computed = run_constant_effect_request(prepared["request_path"], path)
    molecular = {"groups": [{"group": g, "candidates": deepcopy(candidates),
                              "decision": json.loads((run / f"stages/g{g}-adoption.json").read_text()),
                              "production_constants": json.loads((run / f"stages/g{g}-production-constants.json").read_text())}
                             for g, name in enumerate(chosen)],
        "reference": {"input_identity": {"domain": context["domain"], "flow_artifact": context["flow"],
                                           "target_identity": context["target_identity"]}}}
    config = {**context["config"], "project_root": str(tmp_path)}
    return path, computed, molecular, config


def consume(fixture, *, method="mv", endpoint="equal_budget"):
    path, _, molecular, config = fixture
    return _constant_effect_result(path, molecular, config, "F1", method, endpoint)


def test_raw_computation_is_consumed_without_recomputing_rejection_kernel(tmp_path, monkeypatch):
    fixture = raw_constant_result_fixture(tmp_path)
    monkeypatch.setattr("corrective_fusion.constant_effect.certify_constant_effect",
                        lambda *args, **kwargs: pytest.fail("unchanged kernel must be reused"))
    result = consume(fixture)
    assert result["status"] == "undecided"
    assert result["reason"] == "primitive_partition_does_not_separate_positive_V0"
    assert result["inference_eligible"] and result["raw_input_binding_verified"]
    assert not result["kernel_recomputed"]


@pytest.mark.parametrize("method,endpoint", [("ss", "equal_budget"), ("mv", "equal_precision")])
def test_budget_result_cannot_be_relabelled_as_another_method_or_endpoint(tmp_path, method, endpoint):
    result = consume(raw_constant_result_fixture(tmp_path), method=method, endpoint=endpoint)
    assert result["status"] == "undecided"
    assert result["reason"] == "constant_effect_method_or_endpoint_mismatch"


@pytest.mark.parametrize("changed", ["raw_T", "seed", "adoption"])
def test_changed_raw_inputs_invalidate_saved_calculation(tmp_path, changed):
    fixture = raw_constant_result_fixture(tmp_path)
    run = tmp_path / "interface-run"
    if changed == "raw_T":
        path = run / "g0/banks/production_bank-0/certificate/mv-4-6.npy"
        values = np.load(path)
        values[0, 0] += .001
        np.save(path, values)
    else:
        path = run / ("run.json" if changed == "seed" else "stages/g0-adoption.json")
        values = json.loads(path.read_text())
        if changed == "seed":
            values["config"]["config"]["seed"] += 1
        else:
            values["multiview"] = "ss"
        path.write_text(json.dumps(values))
    assert consume(fixture)["reason"] == "constant_effect_raw_inputs_changed_or_unbound"


def test_changed_panel_state_cannot_reuse_same_domain_and_flow_result(tmp_path):
    fixture = raw_constant_result_fixture(tmp_path)
    fixture[2]["groups"][0]["candidates"]["mv"]["alpha"] = [.01]
    assert consume(fixture)["reason"] == "constant_effect_frozen_state_mismatch"


def test_panel_from_another_bank_run_cannot_reuse_same_candidate_result(tmp_path):
    fixture = raw_constant_result_fixture(tmp_path)
    fixture[2]["groups"][0]["production_constants"]["certificates"]["mv"]["estimates"][0] += .001
    assert consume(fixture)["reason"] == "constant_effect_panel_and_raw_group_mismatch"


def test_controlled_calculation_cannot_be_promoted_by_relabelling_pass_flags(tmp_path):
    fixture = raw_constant_result_fixture(tmp_path, controlled=True)
    path, value, _, _ = fixture
    value.update(status="pass", statistical_status="pass", scope="formal_primitive_certificates",
                 inference_eligible=True, panel_consumable=True, complete_raw_calculation=True)
    path.write_text(json.dumps(value))
    assert consume(fixture)["reason"] == "constant_effect_scope_unresolved"


def test_forged_pass_label_is_rejected_by_recalculated_gate(tmp_path):
    fixture = raw_constant_result_fixture(tmp_path)
    path, value, _, _ = fixture
    value.update(status="pass", statistical_status="pass")
    path.write_text(json.dumps(value))
    assert consume(fixture)["reason"] == "constant_effect_status_disagrees_with_computed_gate"


def test_nstar_totality_implementation_limit_survives_panel_consumption(tmp_path):
    result = consume(raw_constant_result_fixture(tmp_path, endpoint="equal_precision"), endpoint="equal_precision")
    assert result["status"] == "undecided"
    assert result["reason"] == "equal_precision_domain_unresolved"
    assert result["reason_category"] == "native_inputs_insufficient"
    assert result["observed_nstar_status"] == "all_frozen"
    assert result["comparison_scope"] == "input_unavailable"
    assert result["domain_status"] == "unresolved"
    assert result["failure_reachability"] == "not_established"


def test_exported_distance_arrays_do_not_certify_constant_or_cost_gates():
    results, config, certificates = panel_fixture()
    result = evaluate_panel(results, config, certificates)
    assert result["gates"]["constant_variance"]["F1"]["ss"]["reason"] == "missing_raw_constant_effect_result"
    assert not result["precision_confirmed"]
    assert result["gates"]["equal_precision_cost"]["status"] == "undecided"
    assert set(result["gates"]["constant_variance_by_endpoint"]) == {"equal_budget", "equal_precision"}


@pytest.mark.parametrize("as_file", [False, True])
def test_existing_configuration_field_reaches_constant_result_map(tmp_path, as_file):
    mapping = {"F1": {"mv": {"equal_budget": "computed.json"}}}
    if as_file:
        path = tmp_path / "constant-results.json"
        path.write_text(json.dumps(mapping))
        setting = "constant-results.json"
    else:
        setting = mapping
    config = {"project_root": str(tmp_path), "physical": {"constant_contribution_certificate": setting}}
    assert _read_certificates(config, None)["constant_effect"] == mapping


def test_constant_results_keep_their_own_binding_when_other_certificates_are_missing(monkeypatch):
    results, config, _ = panel_fixture()
    config["physical"]["constant_contribution_certificate"] = {"F1": {"mv": {"equal_budget": "raw-result.json"}}}
    monkeypatch.setattr("corrective_fusion.panel_workflow._constant_effect_result",
        lambda record, result, config, molecule, method, endpoint: {"status": "undecided", "record": record})
    output = evaluate_panel(results, config)
    assert output["certificate_binding_missing_or_changed"] == ["F1", "F2", "F3", "F4"]
    assert output["gates"]["constant_variance_by_endpoint"]["equal_budget"]["F1"]["mv"]["record"] == "raw-result.json"
