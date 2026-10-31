from fractions import Fraction
import json

import numpy as np
import pytest

from corrective_fusion.config import load_config
from corrective_fusion.examples import AnalyticDomain
from corrective_fusion.runtime import atomic_json
from corrective_fusion.sampling import BoxSplineFlow
from corrective_fusion.reachability.workflow import (verify_run_reachability, finite_geometry_probe_witness,
                                         calibration_certificate_delta)


@pytest.fixture
def native_run(tmp_path):
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    config = load_config(root / "configs/example.json")
    config.update(project_root=str(tmp_path), molecules=[{"id": "analytic", "flow": "flow.pt"}])
    domain = AnalyticDomain()
    flow = BoxSplineFlow(domain.lower, domain.upper, domain.periodic, config["flow"])
    flow.save(tmp_path / "flow.pt")
    run = tmp_path / "run"
    atomic_json(run / "run.json", {"config": {"config": config, "domain": domain.record,
        "flow": flow.artifact_identity(), "molecule": "analytic",
        "target_identity": {"purpose": "controlled_engineering_fixture"}}})
    atomic_json(run / "g0/interior_boxes.json", {"boxes": domain.interior_boxes(), "status": "not_trusted_as_proof"})
    return run, config, domain, flow


def test_native_geometry_failure_is_positive_mass_not_an_observed_nstar_failure(native_run):
    run, _, _, _ = native_run
    result = verify_run_reachability(run, include_conditional=False)
    witness = next(row for row in result["failure_witnesses"] if row["stage"] == "geometry_initialization")
    assert witness["classification"] == "before_valid_X_setup_failure"
    assert witness["probability_lower_symbolic"]["strictly_positive"]
    assert Fraction(witness["probability_lower_symbolic"]["base"]) > 0
    assert witness["log_probability_lower"] < -1000000
    assert witness["no_nstar_reachability"] == "not_established"
    assert result["execution_totality"]["status"] == "refuted"
    assert result["status"] == "counterexample_verified"
    assert result["estimator_domain"]["status"] == "unresolved"
    assert not result["inference_eligible"]


def test_native_proof_keeps_all_uniform_mass_when_boxes_are_refined(native_run):
    run, _, _, _ = native_run
    tree = {"axis": 1, "cut": "1/2", "left": None, "right": None}
    result = verify_run_reachability(run, uniform_tree=tree, include_conditional=False)
    cover = result["uniform_input_cover"]
    assert cover["covered_mass"] == "1" and cover["unprocessed_mass"] == "0"
    assert cover["cells"] == 6
    assert sum((Fraction(row["uniform_box"]["volume"]) for row in cover["leaf_proofs"]), Fraction()) == 1
    assert all(not row["proof"]["region_labels_supplied_by_caller"] for row in cover["leaf_proofs"])


def test_finite_geometry_witness_checks_geometry_instead_of_status_label(native_run):
    _, _, domain, _ = native_run
    boxes = domain.interior_boxes()
    bounds = np.array([np.column_stack((row["lower"], row["upper"])) for row in boxes])
    with pytest.raises(ValueError, match="严格属于O"):
        finite_geometry_probe_witness(domain, bounds[::-1], 100)
    assert finite_geometry_probe_witness(domain, bounds, None)["status"] == "no_finite_cap_witness"


def test_scope_cannot_be_promoted_by_supplied_success_flags_or_resource_limit(native_run):
    run, _, _, _ = native_run
    path = run / "run.json"
    value = json.loads(path.read_text())
    value.update(totality=True, full_stochastic=True, inference_eligible=True)
    atomic_json(path, value)
    result = verify_run_reachability(run, include_conditional=False, max_groups=0)
    assert result["unprocessed_groups"] == [0]
    assert not result["inference_eligible"]
    assert result["status"] == "unresolved"


def test_changed_native_flow_cannot_reuse_stored_identity(native_run):
    import torch
    run, _, _, flow = native_run
    with torch.no_grad():
        next(flow.parameters()).add_(.01)
    flow.save(run.parent / "flow.pt")
    result = verify_run_reachability(run, include_conditional=False)
    assert result["stage_results"]["native_input_binding"]["reason"] == "native_program_inputs_unavailable_or_changed"
    assert not result["failure_witnesses"]
    assert not result["inference_eligible"]


def test_calibration_delta_counts_original_candidates_and_all_scheduled_looks():
    settings = {"looks": [2**i for i in range(18, 23)], "delta": 1/(360*4*5*3*9)}
    rows = [{"name": name} for name in ("base", "ss", "mv")]
    assert calibration_certificate_delta(settings, rows) == settings["delta"] / (3*5)
    with pytest.raises(ValueError, match="原生候选"):
        calibration_certificate_delta(settings, [{"name": "base"}, {"name": "full_l1"}])


def test_missing_conditional_inputs_do_not_claim_H0_was_replayed(native_run):
    run, _, _, _ = native_run
    result = verify_run_reachability(run)
    state = result["stage_results"]["calibration_and_exact_integral_planning"]
    assert state["actual_planning_enclosures_completed"] == 0
    assert state["exact_integral_planning_enclosures_completed"] == 0
    assert state["status"] == "unresolved"
