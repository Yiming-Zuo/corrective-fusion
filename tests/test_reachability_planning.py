from copy import deepcopy

import numpy as np
import pytest

from corrective_fusion.mechanism.intervals import Interval as I
from corrective_fusion.physical.calibration import CalibrationData, Candidate
from corrective_fusion.physical.estimation import PRODUCTION_MENU, plan_sample_size, _ratio_upper
from corrective_fusion.physical.statistics import Interval as PhysicalInterval
from corrective_fusion.reachability.planning import CandidateBox, PlanningLook, planning_box, ratio_upper_box, _certificate_box


def point_bounds(values):
    values = np.asarray(values, float)
    return np.stack((values, values), axis=-1)


def certificate(mean=.5, radius=0.):
    return {"mean_bounds": [[mean, mean]] * 2,
            "ci_lower_bounds": [[mean - radius, mean - radius]] * 2,
            "ci_upper_bounds": [[mean + radius, mean + radius]] * 2,
            "possible_status": ["ok"]}


def base_problem(logs, *, certificate_record=None, quotas=tuple(range(1, 8))):
    logs = np.asarray(logs)
    bounds = point_bounds(logs) if logs.ndim == 1 else logs
    rows = len(bounds)
    cert = certificate() if certificate_record is None else certificate_record
    return planning_box(bounds, np.repeat([0, 1], rows // 2), np.arange(rows),
        CandidateBox.base(rows, quotas=quotas), [PlanningLook(i, cert) for i in range(5)], molecule="F1")


def test_constant_raw_rows_certify_all_seven_quotas_and_first_menu():
    result = base_problem(np.zeros(256))
    assert result["all_paths_have_nstar"] and not result["possible_no_nstar"]
    assert result["possible_nstar"] == [128]
    assert result["quotas"] == list(range(1, 8))
    assert len(result["possible_first_successes"]) == 7
    assert {row["look"] for row in result["possible_first_successes"]} == {0}
    assert result["scope"] == "sample_size_planning"


def test_open_raw_row_box_can_prove_no_qualifying_menu_without_observed_flags():
    logs = np.zeros(256)
    logs[[0, 128]] = 12.
    bounds = np.stack((logs - .0001, logs + .0001), axis=-1)
    result = base_problem(bounds)
    assert result["all_paths_no_nstar"] and not result["possible_nstar"]
    assert all(row["kappa_bounds"][0][0] > 600 for row in result["bounds"])
    assert result["bounds"][0]["by_quota"]["4"]["rows"][-1]["mse_plan"][0] > .0004


@pytest.mark.parametrize("quota", range(1, 8))
def test_point_boxes_enclose_sample_size_planning_for_every_quota(quota):
    rng = np.random.default_rng(400 + quota)
    rows, dimension = 32, 3
    logs = rng.normal(0., .25, rows)
    phi = rng.uniform(-1., 1., (rows, dimension))
    alpha = np.array([.2, -.1, .05])
    folds = [alpha + rng.uniform(-.02, .02, dimension) for _ in range(4)]
    region = np.repeat([0, 1], rows // 2)
    data = CalibrationData(np.zeros((rows, 1)), region, logs, np.zeros(rows),
                           np.zeros(rows), np.zeros((rows, 4)), np.arange(rows))

    class RawDictionary:
        def transform(self, *args, **kwargs):
            return phi

    candidate = Candidate("ss", alpha, k=quota, fold_alpha=folds)
    base_ci = [PhysicalInterval(.5 - 1e-5, .5 + 1e-5)] * 2
    actual = plan_sample_size(candidate, data, RawDictionary(), base_ci, base_ci,
                              molecule="F1", calibration_log_ratio_radius=
                              np.log((.5 + 1e-5) / (.5 - 1e-5)))
    box = CandidateBox.fixed(point_bounds(phi), alpha, folds, quota)
    result = planning_box(point_bounds(logs), region, np.arange(rows), box,
        [PlanningLook(i, certificate(radius=1e-5), certificate(radius=1e-5)) for i in range(5)], molecule="F1")
    first = result["bounds"][0]
    for numeric, interval in zip(actual["kappa_upper"], first["kappa_bounds"]):
        assert I(*interval).contains(numeric)
    for numeric, enclosed in zip(actual["rows"], first["by_quota"][str(quota)]["rows"]):
        for key in ("mse_plan", "free_energy_bias_plan", "half_width_proxy"):
            assert I(*enclosed[key]).contains(numeric[key]), (key, numeric[key], enclosed[key])
    if actual["n_star"] is not None:
        assert actual["n_star"] in result["possible_nstar"]
    else:
        assert result["possible_no_nstar"]


def test_interval_delta_method_contains_all_box_vertices():
    lows = np.array([-.3, .05, .2])
    highs = lows + .02
    tilts = [I(-.2, -.18), I(.05, .07), I(.2, .22)]
    result = ratio_upper_box([I(lo, hi) for lo, hi in zip(lows, highs)], tilts)
    for bits in range(64):
        logs = np.array([highs[j] if bits & (1 << j) else lows[j] for j in range(3)])
        values = np.array([tilts[j].hi if bits & (1 << (j + 3)) else tilts[j].lo for j in range(3)])
        actual = _ratio_upper(logs, values[:, None], np.array([1.]))
        assert result["upper"].contains(actual)


def test_wide_input_box_retains_success_and_failure_branches():
    bounds = np.zeros((256, 2))
    bounds[[0, 128], 1] = 12.
    result = base_problem(bounds)
    assert result["status"] == "unresolved"
    assert result["possible_no_nstar"] and result["possible_nstar"]
    assert not result["all_paths_no_nstar"] and not result["all_paths_have_nstar"]


def test_point_gate_threshold_preserves_first_or_second_look_without_later_reselection():
    uncertain = certificate()
    uncertain["ci_lower_bounds"] = [[.499, .5]] * 2
    uncertain["ci_upper_bounds"] = [[.5, .501]] * 2
    result = planning_box(point_bounds(np.zeros(32)), np.repeat([0, 1], 16), np.arange(32),
        CandidateBox.base(32, quotas=(4,)), [PlanningLook(0, uncertain)] +
        [PlanningLook(i, certificate()) for i in range(1, 5)], molecule="F1")
    assert result["bounds"][0]["point_gate_possible"]
    assert not result["bounds"][0]["point_gate_always"]
    assert result["all_paths_have_nstar"]
    assert result["possible_first_successes"] == [
        {"look": 0, "n_star": 128, "quota_k": 4}, {"look": 1, "n_star": 128, "quota_k": 4}]


def test_full_l1_keeps_unobserved_fold_coefficients_and_all_quotas():
    box = CandidateBox.full_l1(np.zeros((32, 2, 2)))
    assert box.fold_distance(0).contains(4.)
    result = planning_box(point_bounds(np.zeros(32)), np.repeat([0, 1], 16), np.arange(32), box,
        [PlanningLook(i, certificate(), certificate()) for i in range(5)], molecule="F1")
    assert result["covers_unobserved_coefficients"] and not result["fixed_candidate_only"]
    assert result["quotas"] == list(range(1, 8))
    assert result["possible_no_nstar"]


def test_negative_planning_kappa_is_failure_not_clipped_to_success():
    box = CandidateBox.fixed(point_bounds(np.ones((32, 1))), [-1.], [[-1.]] * 4, 4)
    result = planning_box(point_bounds(np.zeros(32)), np.repeat([0, 1], 16), np.arange(32), box,
        [PlanningLook(i, certificate(), certificate()) for i in range(5)], molecule="F1")
    assert result["all_paths_no_nstar"]
    assert result["bounds"][0]["planning_moment_failure_certain"]
    assert result["bounds"][0]["kappa_bounds"][0][1] < 0


def test_incompatible_bank_status_cannot_be_dropped():
    record = certificate()
    record["possible_status"] = ["ok", "incompatible_certificate"]
    result = base_problem(np.zeros(32), certificate_record=record)
    assert result["possible_nstar"] and result["possible_no_nstar"]
    assert not result["all_paths_have_nstar"]


def test_base_near_constant_float_box_does_not_clip_negative_kappa_branch():
    bounds = np.tile([-1e-16, 1e-16], (32, 1))
    result = base_problem(bounds)
    assert result["bounds"][0]["kappa_bounds"][0][0] < 0
    assert result["bounds"][0]["planning_moment_failure_possible"]
    assert result["possible_no_nstar"]


def test_unseparated_positive_constants_preserve_failure_without_division_claim():
    record = certificate()
    record["ci_lower_bounds"] = [[0., .5]] * 2
    result = base_problem(np.zeros(32), certificate_record=record)
    assert result["possible_no_nstar"] and not result["all_paths_have_nstar"]


def test_real_eb_radius_does_not_tighten_unverified_native_mean_relationship():
    record = {"mean_bounds": [[.4, .6]] * 2, "ci_lower_bounds": [[.39999, .6]] * 2,
              "ci_upper_bounds": [[.4, .60001]] * 2, "possible_status": ["ok"],
              "eb_radius_bounds": [[0., 1e-5]] * 2, "floor_error_bounds": [[0., 0.]] * 2,
              "eb_center_offset_bounds": [[0., 0.]] * 2}
    result = base_problem(np.zeros(32), certificate_record=record)
    assert result["bounds"][0]["base_point_error"][1] > .002
    assert result["possible_no_nstar"]
    corrupt = deepcopy(record)
    corrupt["ci_lower_bounds"] = [[.1, .2]] * 2
    assert base_problem(np.zeros(32), certificate_record=corrupt)["possible_no_nstar"]


@pytest.mark.parametrize("mean,radius", [(0.002108523959022651, 2.1085232561811256e-06),
                                         (1.370430427481565, .0013704299706712782)])
@pytest.mark.parametrize("has_center_relation", [False, True])
def test_native_nextafter_at_point_gate_boundary_cannot_be_tightened_away(mean, radius, has_center_relation):
    low = float(np.nextafter(mean - radius, 0.))
    high = float(np.nextafter(mean + radius, np.inf))
    native = max(-float(np.nextafter(np.log(low / high), -np.inf)),
                 float(np.nextafter(np.log(high / low), np.inf)))
    record = {"mean_bounds": [[mean, mean]] * 2, "ci_lower_bounds": [[low, low]] * 2,
              "ci_upper_bounds": [[high, high]] * 2, "possible_status": ["ok"],
              "eb_radius_bounds": [[radius, radius]] * 2, "floor_error_bounds": [[0., 0.]] * 2}
    if has_center_relation:
        record["eb_center_offset_bounds"] = [[0., 0.]] * 2
    enclosed = _certificate_box(record)
    assert native > .002
    assert enclosed["point_error"].contains(native)
    assert not enclosed["point_gate_always"]


def test_eb_center_offset_is_not_assumed_zero_when_absent():
    record = {"mean_bounds": [[.4, .6]] * 2, "ci_lower_bounds": [[.39, .59]] * 2,
              "ci_upper_bounds": [[.41, .61]] * 2, "possible_status": ["ok"],
              "eb_radius_bounds": [[0., 1e-5]] * 2, "floor_error_bounds": [[0., 0.]] * 2}
    result = _certificate_box(record)
    assert not result["point_gate_always"]
    assert result["eb_relation_used"] is False


def test_unprocessed_looks_and_wrong_fold_identity_are_not_silently_discarded():
    bad = certificate(radius=.01)
    candidate = CandidateBox.base(32, quotas=(4,))
    result = planning_box(point_bounds(np.zeros(32)), np.repeat([0, 1], 16), np.arange(32), candidate,
                          [PlanningLook(0, bad)], molecule="F1")
    assert result["possible_no_nstar"] and result["possible_nstar"] == list(PRODUCTION_MENU)
    assert result["look_coverage"] == "unprocessed_looks_retained"
    with pytest.raises(ValueError, match="重复"):
        planning_box(point_bounds(np.zeros(32)), np.repeat([0, 1], 16), np.zeros(32), candidate,
                     [PlanningLook(i, bad) for i in range(5)], molecule="F1")
    with pytest.raises(ValueError, match="11值"):
        planning_box(point_bounds(np.zeros(32)), np.repeat([0, 1], 16), np.arange(32), candidate,
                     [PlanningLook(i, bad) for i in range(5)], molecule="F1", menu=[128, 512])
