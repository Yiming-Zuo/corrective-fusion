from fractions import Fraction
from dataclasses import replace
import json
import math

import numpy as np
import pytest

from corrective_fusion.constant_effect import (
    BankNode,
    ConstantEffectGroup,
    DecisionGraph,
    DeploymentState,
    NormalizerDecision,
    ProgramFailureCertificate,
    ProposalPartition,
    UniformProgramEnvelope,
    _transition_kernels,
    certify_constant_effect,
    constant_effect_feature_identity,
    constant_effect_input_identity,
    coupled_output_bound,
    coupled_region_moments,
    group_from_raw_banks,
    load_constant_effect_request,
    prepare_constant_effect_request,
    regional_law,
    rejection_failure_upper,
    run_constant_effect_request,
)
from corrective_fusion.mechanism.intervals import Interval as I, isum


def four_atom_measure(target_over_pre=(1.2, 2.8, 1.2, 2.8)):


    return ProposalPartition.controlled(
        [.25, .25, .25, .25], [0, 0, 1, 1], target_over_pre,
        {"contrast": np.array([[-1.], [1.], [-1.], [1.]])},
        "exact-four-atom-target-and-proposal",
    )


def opposite_tilts():
    radius = math.log(2) / 2


    actual = DeploymentState("actual", "contrast", (radius,), 1, 8,
                             normalizers=(.36*math.sqrt(2), .36*math.sqrt(2)))
    exact = DeploymentState("exact", "contrast", (-radius,), 2, 8)
    return actual, exact


def assert_encloses(interval, value, width=1e-10):
    assert interval.lo <= float(value) <= interval.hi
    assert interval.width < width


def test_joint_rejection_kernel_matches_independent_rational_calculation():
    partition = four_atom_measure()
    actual, exact = opposite_tilts()
    assert (actual.count(0), exact.count(0)) == (1, 2)
    result = coupled_region_moments(partition, actual, exact, 0)
    assert result["status"] == "joint_rejection_kernel"

    expected = (Fraction(1), Fraction(24, 25), Fraction(2),
                Fraction(23112, 15625), Fraction(1953, 1000), Fraction(401, 100))
    for bounds, value in zip(result["terminal_moments"], expected):
        assert_encloses(I(*bounds), value)
    assert_encloses(result["difference_second"], Fraction(132167, 250000))

    second = I(*result["terminal_moments"][5]) / 4
    mean = I(*result["terminal_moments"][2]) / 2
    assert_encloses(second-mean.square(), Fraction(1, 400))


def test_all_active_patterns_keep_probability_mass_and_freeze_finished_side():
    partition = four_atom_measure()
    actual, exact = opposite_tilts()
    a = regional_law(partition, actual, 0)
    b = regional_law(partition, exact, 0)
    for active in ((True, True), (True, False), (False, True)):
        kernels = _transition_kernels(partition, a, b, active)
        feasible = {mode: values for mode, values in kernels.items()
                    if all(active[i] or not mode[i] for i in (0, 1))}
        assert_encloses(isum(values[0] for values in feasible.values()), 1.)
        for values in feasible.values():
            if not active[0]:
                for column in (1, 3, 4):
                    assert values[column].contains(0.)
                    assert values[column].width < 1e-300
            if not active[1]:
                for column in (2, 4, 5):
                    assert values[column].contains(0.)
                    assert values[column].width < 1e-300


def test_acceptance_mass_is_not_the_regional_normalizer():
    partition = four_atom_measure()
    _, exact = opposite_tilts()
    law = regional_law(partition, exact, 0)
    assert_encloses(law.accepted_mass, Fraction(3, 8))
    assert_encloses(law.normalizer, 3*math.sqrt(2)/8)
    assert law.normalizer.lo > law.accepted_mass.hi
    assert_encloses(law.mean, 1.)

    wrong = DeploymentState("wrong-mass", exact.family, exact.alpha, exact.quota_k,
                            exact.n_star, normalizers=(3/8, 3/8))
    assert_encloses(regional_law(partition, wrong, 0).mean, 1/math.sqrt(2))


def test_different_nstar_and_quota_use_the_same_accepted_prefix():
    partition = four_atom_measure((1., 3., 1., 3.))
    actual = DeploymentState("actual", "contrast", (0.,), 1, 8, normalizers=(.6, .6))
    exact = DeploymentState("exact", "contrast", (0.,), 2, 16)
    assert (actual.count(0), exact.count(0), actual.count(1), exact.count(1)) == (1, 4, 7, 12)
    result = coupled_region_moments(partition, actual, exact, 0)
    assert result["status"] == "same_stream_prefix_identity"

    assert_encloses(result["difference_second"], Fraction(5, 16))
    output = coupled_output_bound(partition, actual, exact)
    assert output["status"] == "bounded"
    assert output["quota"] == [1, 2] and output["nstar"] == [8, 16]


def test_constant_target_weights_do_not_invent_positive_reference_variance():
    partition = four_atom_measure((2., 2., 2., 2.))
    state = DeploymentState("constant", "contrast", (0.,), 4, 8)
    for region in (0, 1):
        law = regional_law(partition, state, region)
        assert law.variance_lower == 0.
        assert_encloses(law.mean, 1.)
    output = coupled_output_bound(partition, state, state)
    assert output["status"] == "bounded" and output["variance_lower"] == 0.
    groups = [ConstantEffectGroup(partition, state, (state,), ()) for _ in range(5)]
    assert certify_constant_effect(groups)["status"] != "pass"


def test_unlimited_rejection_needs_no_artificial_failure_fallback():
    partition = four_atom_measure()
    actual, exact = opposite_tilts()
    result = coupled_output_bound(partition, actual, exact)
    assert result["status"] == "bounded"
    assert result["failure_probability_upper"] == [0., 0.]


def test_finite_cap_without_scalar_fallback_is_unresolved():
    partition = four_atom_measure()
    actual = DeploymentState("capped", "contrast", (0.,), 4, 8, max_proposals=1)
    exact = DeploymentState("exact", "contrast", (0.,), 4, 8)
    result = coupled_output_bound(partition, actual, exact)
    assert result["status"] == "unresolved"
    assert result["reason"] == "finite_cap_has_no_defined_scalar_fallback"
    assert result["distance_upper"] is None
    assert rejection_failure_upper(4, 1, .5) == 1.
    assert rejection_failure_upper(4, None, .5) == 0.


def test_finite_fallback_and_cpu_budget_preserve_full_coupling_envelope():
    partition = four_atom_measure()
    first, second = opposite_tilts()
    result = coupled_region_moments(partition, first, second, 0, max_cells=1)
    assert result["status"] == "full_coupling_envelope"
    assert result["difference_second"].hi >= float(Fraction(132167, 250000))
    first = DeploymentState("capped-a", first.family, first.alpha, 1, 8, first.normalizers,
                            max_proposals=1, scalar_failure_fallback=.5)
    second = DeploymentState("capped-b", second.family, second.alpha, 2, 8,
                             max_proposals=1, scalar_failure_fallback=.5)
    result = coupled_output_bound(partition, first, second)
    assert result["status"] == "bounded"
    assert result["distance_upper"] >= 0 and result["variance_lower"] == 0.
    assert all(0 < value <= 1 for value in result["failure_probability_upper"])


def test_partition_rejects_samples_mislabeled_as_probability_coverage():
    with pytest.raises(ValueError, match="完整 q_pre"):
        ProposalPartition(np.array([[.5, .5], [.5, .5]]), np.array([0, 1]),
                          np.zeros((2, 2)), {"f": np.zeros((2, 1, 2))},
                          "sample-extrema", scope="observed_reference_samples")


def test_coefficient_envelope_is_not_mistaken_for_identical_proposal():
    partition = ProposalPartition.controlled(
        [.25]*4, [0, 0, 1, 1], [.4, 3.6, 2., 2.],
        {"contrast": np.array([[-1.], [1.], [0.], [0.]])},
        "coefficient-neighborhood-with-constant-open-region",
    )
    actual = DeploymentState("actual", "contrast", (0.,), 4, 8)
    epsilon = 1e-5
    concrete = DeploymentState("concrete", "contrast", (epsilon,), 4, 8)
    envelope = DeploymentState("whole-neighborhood", "contrast", (0.,), 4, 8,
                               alpha_radius=epsilon)
    closed = coupled_region_moments(partition, actual, concrete, 0)


    maximum = max(closed["actual"].support.hi, closed["exact"].support.hi)
    derivative_lower = I(1., 1.) / (I(maximum, maximum)+1).square()
    true_distance_lower = (derivative_lower.square()*closed["difference_second"]).lo
    assert true_distance_lower > 5e-8
    complete = coupled_output_bound(partition, actual, envelope)
    assert complete["status"] == "bounded"
    assert complete["distance_upper"] >= true_distance_lower


def complete_controlled_program(*, constant_target=False, observed_branch_change=False):
    target = [2., 2., 2., 2.] if constant_target else [1., 3., 1., 3.]
    partition = ProposalPartition.controlled(
        [.25]*4, [0, 0, 1, 1], target,
        {"contrast": np.array([[-.01], [.01], [-.01], [.01]])},
        "controlled-full-program-target-proposal-measure",
    )
    below = DeploymentState("below", "contrast", (0.,), 4, 8)
    above = DeploymentState("above", "contrast", (.01,), 3, 16)
    graph = DecisionGraph(
        {"choose": NormalizerDecision("choose", {"below.C": 1., "below.O": -1.},
                                      .005, "below", "above")},
        {"below": below, "above": above}, "choose", "complete_controlled_program",
        ("optimization", "solver", "selection", "quota", "planning", "validation", "production", "failure"),
        "controlled-two-leaf-finite-program-with-all-branches",
    )
    keys = {"below": ("below.C", "below.O"), "above": ("above.C", "above.O")}
    groups = []
    for group in range(5):
        banks = []
        for index, state in enumerate((below, above)):
            for region, label in enumerate(("C", "O")):
                mean = regional_law(partition, state, region).normalizer
                rng = np.random.default_rng(1000+10*group+2*index+region)
                values = mean.mid+rng.uniform(-.002, .002, 16384)
                if observed_branch_change and group == 0 and state.name == "below":

                    values[:] = mean.mid + (.0019 if region == 0 else -.0019)
                banks.append(BankNode(
                    f"{state.name}.{label}", values, mean,
                    I(mean.lo-.002, mean.hi+.002), (4096, 16384),
                    "independent-controlled-uniform-pair-law",
                ))
        groups.append(group_from_raw_banks(
            partition, graph, banks, keys, group_id=f"controlled-group-{group}",
            random_stream_ids=tuple(f"bank-generator-{1000+10*group+index}" for index in range(4)),
        ))
    uniform = UniformProgramEnvelope(partition, graph, groups[0].bank_nodes, keys,
                                     thresholds=(.0005, .001))
    return groups, uniform


def test_raw_banks_full_graph_joint_kernel_and_five_group_gate():
    groups, uniform = complete_controlled_program()
    result = certify_constant_effect(groups, uniform_program=uniform)
    assert result["status"] == "pass"
    assert result["scope"] == "controlled_verification"
    assert result["uses_exported_summary_arrays"] is False
    assert len(result["computed_group_distances_upper"]) == 5
    assert min(result["computed_group_variances_lower"]) > 0
    certificate = result["uniform_program"]
    assert certificate["tail_correction"] > 0
    assert set(certificate["full_graph"]["actual_terminals"]) == {"below", "above"}
    assert all(layer["actual_terminals"] == ["below"] for layer in certificate["layers"])
    assert result["B_D"] == certificate["B_D"]
    assert result["bet_lower"] >= 360
    assert all(report["banks"] and report["branch_change_tail"] > 0 for report in result["groups"])


def test_actual_branch_change_retains_different_quota_nstar_and_tail():
    groups, uniform = complete_controlled_program(observed_branch_change=True)
    assert groups[0].actual.name == "above"
    assert (groups[0].actual.quota_k, groups[0].actual.n_star) == (3, 16)
    assert {state.name for state in groups[0].exact_states} == {"below"}
    result = certify_constant_effect(groups, uniform_program=uniform)
    report = result["groups"][0]
    assert report["actual_state"] == "above"
    assert report["branch_change_tail"] > 0
    assert report["raw_conditional_distance_upper"] > report["truncated_distance_upper"]
    state_pair = report["all_reachable"]["states"][0]
    assert state_pair["quota"] == [3, 4] and state_pair["nstar"] == [16, 8]


def test_full_graph_cannot_pass_without_positive_exact_algorithm_variance():
    groups, uniform = complete_controlled_program(constant_target=True)
    result = certify_constant_effect(groups, uniform_program=uniform)
    assert result["status"] == "undecided"
    assert result["reason"] == "primitive_partition_does_not_separate_positive_V0"
    assert result["computed_group_variances_lower"] == [0.]*5
    assert result["uniform_program"]["tail_correction"] > 0


@pytest.mark.parametrize("change", ["bank_support", "actual_candidate", "feature_partition"])
def test_uniform_full_graph_must_cover_each_group_before_truncating(change):
    groups, uniform = complete_controlled_program()
    if change == "bank_support":
        node = groups[2].bank_nodes[0]
        changed = replace(node, support=I(node.support.lo-.001, node.support.hi+.001))
        groups[2].bank_nodes = [changed, *groups[2].bank_nodes[1:]]
    elif change == "actual_candidate":
        groups[2].actual = replace(groups[2].actual, alpha=(.02,))
    else:
        original = groups[2].partition


        groups[2].partition = replace(original, features={"contrast": -original.features["contrast"]})
    result = certify_constant_effect(groups, uniform_program=uniform)
    assert result["status"] == "undecided"
    assert "cover" in result["reason"] or "outside" in result["reason"]


def test_raw_bank_mean_and_support_must_be_compatible():
    with pytest.raises(ValueError, match="范围"):
        BankNode("contradictory", np.full(16, .5), I(.6, .7), I(.4, .55),
                 (8, 16), "impossible-raw-integrand-certificate")
    with pytest.raises(ValueError, match="范围"):
        BankNode("outside", np.r_[np.full(15, .5), .6], I(.49, .51), I(.4, .55),
                 (8, 16), "sample-outside-certified-integrand")


@pytest.mark.parametrize("change", ["prefix", "true_mean", "stale_point_constant"])
def test_group_bank_process_is_bound_to_uniform_process_and_raw_rows(change):
    groups, uniform = complete_controlled_program()
    if change == "stale_point_constant":
        groups[1].actual = replace(groups[1].actual, normalizers=(.501, .501))
    else:
        node = groups[1].bank_nodes[0]
        if change == "prefix":
            altered = replace(node, prefixes=(4096, 8192, 16384))
        else:
            altered = replace(node, true_mean=I(node.true_mean.lo-.0001, node.true_mean.hi+.0001))
        groups[1].bank_nodes = [altered, *groups[1].bank_nodes[1:]]
    result = certify_constant_effect(groups, uniform_program=uniform)
    assert result["status"] == "undecided"
    assert result["reason"] in ("uniform_bank_process_does_not_cover_group",
                                "actual_constant_not_computed_from_registered_raw_prefix")


@pytest.mark.parametrize("change", ["duplicate_group", "shared_random_stream", "missing_random_stream"])
def test_five_group_outer_gate_requires_independent_group_stream_identity(change):
    groups, uniform = complete_controlled_program()
    if change == "duplicate_group":
        groups = [groups[0]]*5
    elif change == "shared_random_stream":
        groups[1].random_stream_ids = (groups[0].random_stream_ids[0], *groups[1].random_stream_ids[1:])
    else:
        groups[2].random_stream_ids = ()
    result = certify_constant_effect(groups, uniform_program=uniform)
    assert result["status"] == "undecided"
    assert "independent" in result["reason"] or "stream" in result["reason"] or "group" in result["reason"]


def test_early_stopping_keeps_all_planned_looks_in_unconditional_bounds():
    values = np.array([.491, .509, .495, .505])
    stopped = BankNode("planned", values, I(.5, .5), I(.49, .51), (4, 8, 16), "raw-bounded-mean")
    shortened = replace(stopped, prefixes=(4,))
    assert [row["pairs"] for row in stopped.observed_errors()] == [4]
    assert stopped.stopped_squared_log_error_upper() > shortened.stopped_squared_log_error_upper()
    assert stopped.log_error_tail(.015) > shortened.log_error_tail(.015)
    groups, uniform = complete_controlled_program()
    banks = [replace(node, values=node.values[:4096]) for node in groups[0].bank_nodes]
    group = group_from_raw_banks(groups[0].partition, uniform.graph, banks, uniform.normalizer_keys,
                                group_id="early-stop", random_stream_ids=("independent-early-bank",))
    selected_keys = uniform.normalizer_keys[group.actual.name]
    lookup = {node.name: node for node in banks}
    assert group.actual.normalizers == tuple(math.fsum(lookup[key].values.tolist())/4096 for key in selected_keys)
    assert all(node.prefixes == (4096, 16384) for node in group.bank_nodes)


def test_exact_program_template_cannot_keep_estimated_normalizers():
    _, uniform = complete_controlled_program()
    uniform.graph.terminals = {**uniform.graph.terminals,
        "below": replace(uniform.graph.terminals["below"], normalizers=(.5, .5))}
    with pytest.raises(ValueError, match="H0"):
        uniform.compile()


@pytest.mark.parametrize("kwargs", [dict(quota_k=4.), dict(n_star=8.), dict(max_proposals=3.5)])
def test_production_counts_are_integer_program_states(kwargs):
    values = dict(name="invalid", family="contrast", alpha=(0.,), quota_k=4, n_star=8)
    values.update(kwargs)
    with pytest.raises(ValueError):
        DeploymentState(**values)


def test_bank_prefixes_are_integer_counts_and_weight_gap_is_a_lower_bound():
    with pytest.raises(ValueError, match="look"):
        BankNode("fractional-prefix", np.full(8, .5), I(.5, .5), I(.4, .6),
                 (4., 8), "raw-counts")
    gap = 2.**-40
    partition = four_atom_measure((2., 2.+gap, 2., 2.+gap))
    state = DeploymentState("almost-constant", "contrast", (0.,), 4, 8)
    true_variance = 2.**-84
    law = regional_law(partition, state, 0)
    assert 0 <= law.variance_lower <= true_variance
    assert law.variance_upper >= true_variance


@pytest.mark.parametrize("fallback", [None, .5])
def test_explicit_nonzero_oracle_failure_is_not_ignored_for_controlled_measure(fallback):
    _, uniform = complete_controlled_program()
    uniform.failure_certificate = ProgramFailureCertificate(
        "controlled-engine-can-fail", 5000, 1e-8, 0., scalar_failure_fallback=fallback)
    result = uniform.compile()
    assert result["status"] == "unresolved"
    assert result["reason"] == ("legal_HF_or_numerical_failure_leaves_output_undefined" if fallback is None
                                else "nonzero_oracle_failure_needs_explicit_joint_fallback_kernel")


def write_runtime_interface_fixture(tmp_path, *, groups=5, no_nstar=False):

    run = tmp_path / "interface-run"
    run.mkdir()

    def save(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"interface_fixture": True, **value}), encoding="utf-8")

    seed, molecule = 0, 17
    settings = {"groups": groups, "production": 512, "n_star_menu": [128, 512, 768],
                "calibration": 256, "validation": 512}
    configuration = {"seed": seed, "physical": settings, "rt_kcal_mol": .59616,
                     "limits": {"max_rejection_proposals": 10000}}
    save(run / "run.json", {"config": {"molecule": "F1", "config": configuration}, "stages": {}})
    chosen_names = ["mv", "ss", "base", "mv", "ss"]
    candidates = {
        "base": {"name": "base", "alpha": [0.], "source": 0, "beta_index": 0,
                 "bandwidth_index": 0, "variant": "base", "k": 4, "n_star": 128, "status": "ok"},
        "ss": {"name": "ss", "alpha": [.01], "source": 1, "beta_index": 1,
               "bandwidth_index": 1, "variant": "ss", "k": 3, "n_star": 512, "status": "ok"},
        "mv": {"name": "mv", "alpha": [.02], "source": 2, "beta_index": 2,
               "bandwidth_index": 2, "variant": "mv", "k": 5, "n_star": None if no_nstar else 768, "status": "ok"},
    }
    raw = np.array([[.5-1/64, .5+1/64], [.5+1/64, .5-1/64],
                    [.5-1/128, .5+1/128], [.5+1/128, .5-1/128]])
    response_map = {}
    for group in range(5):
        chosen = chosen_names[group]
        response_map[f"g{group}/{chosen}"] = "response"
        stage = run / "stages"
        save(stage / f"g{group}-freeze.json", {"frozen_before_validation": True, "candidates": candidates})
        save(stage / f"g{group}-adoption.json", {"baseline": "ss", "multiview": chosen})
        save(stage / f"g{group}-production-protocol.json", {
            "scheme": "independent_region_streams_v1", "region_channels": [0, 1],
            "paired_methods_share_within_region": True, "seed": seed, "group": group, "molecule_code": molecule})
        certificate = {"status": "ok", "estimates": raw.mean(axis=0).tolist(),
                       "intervals": [{"low": .48, "high": .52}, {"low": .48, "high": .52}],
                       "structural_support": [[.47, .47], [.53, .53]]}
        look = {"certificate_pairs": 4, "certificates": {chosen: certificate}}
        save(stage / f"g{group}-production-constants.json", {
            "method_stops": {"mv": 0}, "looks": [look], "certificates": {chosen: certificate}})
        bank = run / f"g{group}" / "banks"
        save(bank / "context.json", {"group": group, "seed": seed, "molecule": molecule,
                                    "settings": {"looks": [16, 32, 64]}})
        role = bank / "production_bank-0"
        role.mkdir()
        (role / "candidates.json").write_text(json.dumps(list(candidates.values())), encoding="utf-8")
        save(role / "controls.json", {"controls": {chosen: {"floor_error": [0., 0.]}}})
        save(role / "look-0.json", look)
        (role / "certificate").mkdir()
        np.save(role / "certificate" / f"{chosen}-4-6.npy", raw[:2])
        np.save(role / "certificate" / f"{chosen}-6-8.npy", raw[2:])
    partition = four_atom_measure((1., 3., 1., 3.))
    primitive = tmp_path / "primitive.json"
    save(primitive, {"partition": {
        "probability": partition.probability.tolist(), "region": partition.region.tolist(),
        "log_target_over_pre": partition.log_target_over_pre.tolist(),
        "features": {"response": partition.features["contrast"].tolist()},
        "certificate_id": "serialization-fixture-only", "scope": "exact_controlled_measure"},
        "response_family_map": response_map,
        "input_identity": constant_effect_input_identity(run),
        "feature_input_identity": {f"g{group}/{chosen}": constant_effect_feature_identity(run, group, chosen)
                                   for group, chosen in enumerate(chosen_names)}})
    return run, primitive, chosen_names, candidates


def test_request_adapter_extracts_five_actual_states_and_raw_prefixes(tmp_path):
    run, primitive, chosen, candidates = write_runtime_interface_fixture(tmp_path)
    prepared = prepare_constant_effect_request(run, primitive, "mv")
    assert prepared["status"] == "prepared" and prepared["groups"] == 5
    assert prepared["scalar_failure_fallback"] is None
    request = json.loads(open(prepared["request_path"], encoding="utf-8").read())
    for group, row in enumerate(request["groups"]):
        expected = candidates[chosen[group]]
        assert row["actual"]["alpha"] == expected["alpha"]
        assert row["actual"]["quota_k"] == expected["k"]
        assert row["actual"]["n_star"] == 512
        assert row["actual"]["scalar_failure_fallback"] is None
        assert "normalizers" not in row["actual"]
        assert all(node["prefixes"] == [4, 12, 28] for node in row["banks"])
        assert set(row["selected_prefixes"].values()) == {4}
        assert all(f"/0/17/{group}/" in stream for stream in row["random_stream_ids"])
    loaded, program, _ = load_constant_effect_request(prepared["request_path"])
    assert len(loaded) == 5 and all(group.actual.normalizers == (.5, .5) for group in loaded)
    assert all(len(node.values) == 4 and node.prefixes == (4, 12, 28) for group in loaded for node in group.bank_nodes)
    assert program.scalar_failure_fallback is None


@pytest.mark.parametrize("failure", ["configured_four", "missing_group", "old_protocol"])
def test_request_adapter_does_not_certify_incomplete_or_old_runtime(tmp_path, failure):
    run, primitive, _, _ = write_runtime_interface_fixture(tmp_path, groups=4 if failure == "configured_four" else 5)
    if failure == "missing_group":
        (run / "stages/g4-adoption.json").unlink()
    elif failure == "old_protocol":
        path = run / "stages/g2-production-protocol.json"
        row = json.loads(path.read_text())
        row["scheme"] = "shared_single_rng_v0"
        path.write_text(json.dumps(row))
    result = prepare_constant_effect_request(run, primitive, "mv")
    assert result["status"] == "undecided"
    assert result["reason"] in ("requires_five_complete_independent_groups", "missing_complete_raw_group_state",
                                "actual_production_stream_does_not_match_joint_kernel")


@pytest.mark.parametrize("failure", ["gap", "missing_prefix", "wrong_shape"])
def test_request_adapter_requires_contiguous_complete_raw_T_chunks(tmp_path, failure):
    run, primitive, chosen, _ = write_runtime_interface_fixture(tmp_path)
    folder = run / "g1/banks/production_bank-0/certificate"
    path = folder / f"{chosen[1]}-6-8.npy"
    if failure == "gap":
        path.rename(folder / f"{chosen[1]}-7-9.npy")
    elif failure == "missing_prefix":
        path.unlink()
    else:
        np.save(path, np.full((1, 2), .5))
    result = prepare_constant_effect_request(run, primitive, "mv")
    assert result["status"] == "undecided"
    assert result["reason"] in ("raw_T_chunks_overlap_or_have_gaps", "raw_T_prefix_missing", "raw_T_chunk_shape_mismatch")


@pytest.mark.parametrize("failure", ["handwritten_normalizer", "changed_point_record", "missing_chunk"])
def test_request_loader_recomputes_constants_and_blocks_summary_substitution(tmp_path, failure):
    run, primitive, chosen, _ = write_runtime_interface_fixture(tmp_path)
    prepared = prepare_constant_effect_request(run, primitive, "mv")
    path = prepared["request_path"]
    if failure == "handwritten_normalizer":
        request = json.loads(open(path, encoding="utf-8").read())
        request["groups"][0]["actual"]["normalizers"] = [.5, .5]
        with open(path, "w", encoding="utf-8") as stream:
            json.dump(request, stream)
        with pytest.raises(ValueError, match="汇总"):
            load_constant_effect_request(path)
    elif failure == "changed_point_record":
        record = run / "g0/banks/production_bank-0/look-0.json"
        data = json.loads(record.read_text())
        data["certificates"][chosen[0]]["estimates"][0] = .501
        record.write_text(json.dumps(data))

        stage_path = run / "stages/g0-production-constants.json"
        stage = json.loads(stage_path.read_text())
        stage["looks"][0]["certificates"][chosen[0]] = data["certificates"][chosen[0]]
        stage["certificates"][chosen[0]] = data["certificates"][chosen[0]]
        stage_path.write_text(json.dumps(stage))
        with pytest.raises(ValueError, match="原始T前缀"):
            load_constant_effect_request(path)
    else:
        (run / "g0/banks/production_bank-0/certificate" / f"{chosen[0]}-4-6.npy").unlink()
        with pytest.raises(FileNotFoundError):
            load_constant_effect_request(path)


def test_native_program_never_gains_a_scalar_failure_fallback_from_primitive_input(tmp_path):
    run, primitive, _, _ = write_runtime_interface_fixture(tmp_path)
    data = json.loads(primitive.read_text())
    data["program_failure_certificate"] = {
        "certificate_id": "injected-fallback", "maximum_hf_queries": 5000,
        "per_query_hf_failure_upper": 0., "numerical_failure_upper": 0.,
        "scalar_failure_fallback": .5}
    primitive.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="不能新增"):
        prepare_constant_effect_request(run, primitive, "mv")


def test_equal_precision_distinguishes_unverified_totality_from_observed_failure(tmp_path):
    run, primitive, _, _ = write_runtime_interface_fixture(tmp_path)
    prepared = prepare_constant_effect_request(run, primitive, "mv", endpoint="equal_precision")
    assert prepared["status"] == "prepared"
    result = run_constant_effect_request(prepared["request_path"])
    assert result["status"] == "undecided"
    assert result["reason"] == "equal_precision_domain_unresolved"
    assert result["reason_category"] == "native_inputs_insufficient"
    assert result["observed_nstar_status"] == "all_frozen"
    assert result["observed_nstar"] == [768, 512, 128, 768, 512]
    assert result["comparison_scope"] == "input_unavailable"
    assert result["domain_status"] == "unresolved"
    assert result["failure_reachability"] == "not_established"
    assert prepared["program_coverage"] == "defined_outputs_only"


def test_actual_missing_nstar_is_normal_failure_and_keeps_fixed_budget_request(tmp_path):
    run, primitive, _, _ = write_runtime_interface_fixture(tmp_path, no_nstar=True)
    missing = prepare_constant_effect_request(run, primitive, "mv", endpoint="equal_precision")
    assert missing["status"] == "undecided"
    assert missing["reason"] == "no_nstar_frozen_on_calibration"
    assert missing["reason_category"] == "observed_algorithm_outcome"
    assert missing["observed_nstar_status"] == "missing"
    assert missing["group"] == 0
    budget = prepare_constant_effect_request(run, primitive, "mv", endpoint="equal_budget")
    assert budget["status"] == "prepared"


@pytest.mark.parametrize("drift", ["stage_point", "stage_interval", "bank_point", "stage_last_dictionary"])
def test_request_preparation_binds_actual_stage_and_selected_bank_certificate(tmp_path, drift):
    run, primitive, chosen, _ = write_runtime_interface_fixture(tmp_path)
    stage_path = run / "stages/g0-production-constants.json"
    bank_path = run / "g0/banks/production_bank-0/look-0.json"
    stage, bank = json.loads(stage_path.read_text()), json.loads(bank_path.read_text())
    if drift == "stage_point":
        stage["looks"][0]["certificates"][chosen[0]]["estimates"][0] = .501
    elif drift == "stage_interval":
        stage["looks"][0]["certificates"][chosen[0]]["intervals"][0]["low"] = .479
    elif drift == "bank_point":
        bank["certificates"][chosen[0]]["estimates"][1] = .501
    else:
        stage["method_stops"]["mv"] = None
        stage["certificates"][chosen[0]]["estimates"][0] = .501
    stage_path.write_text(json.dumps(stage))
    bank_path.write_text(json.dumps(bank))
    result = prepare_constant_effect_request(run, primitive, "mv")
    assert result["status"] == "undecided"
    assert "certificate" in result["reason"] or "constant" in result["reason"] or "look" in result["reason"]


@pytest.mark.parametrize("last_dictionary", [False, True])
def test_request_loader_rechecks_actual_stage_after_request_was_created(tmp_path, last_dictionary):
    run, primitive, chosen, _ = write_runtime_interface_fixture(tmp_path)
    stage_path = run / "stages/g0-production-constants.json"
    stage = json.loads(stage_path.read_text())
    if last_dictionary:
        stage["method_stops"]["mv"] = None
        stage_path.write_text(json.dumps(stage))
    prepared = prepare_constant_effect_request(run, primitive, "mv")
    assert prepared["status"] == "prepared"
    if last_dictionary:
        stage["certificates"][chosen[0]]["estimates"][0] = .501
    else:
        stage["looks"][0]["certificates"][chosen[0]]["estimates"][0] = .501
    stage_path.write_text(json.dumps(stage))
    with pytest.raises(ValueError):
        load_constant_effect_request(prepared["request_path"])


@pytest.mark.parametrize("field", ["target_identity", "flow", "dictionary", "sources"])
def test_primitive_partition_identity_must_match_its_owning_inputs(tmp_path, field):
    run, primitive, chosen, _ = write_runtime_interface_fixture(tmp_path)
    data = json.loads(primitive.read_text())
    if field in ("target_identity", "flow"):
        data["input_identity"][field] = {"wrong_fixture_identity": field}
    else:
        data["feature_input_identity"][f"g0/{chosen[0]}"][field] = {"wrong_fixture_identity": field}
    primitive.write_text(json.dumps(data))
    result = prepare_constant_effect_request(run, primitive, "mv")
    assert result["status"] == "undecided"
    assert result["reason"] in ("primitive_partition_input_identity_missing_or_mismatched",
                                "primitive_feature_partition_input_identity_missing_or_mismatched")


@pytest.mark.parametrize("field", ["target_identity", "flow", "energy_anchor", "dictionary", "sources"])
def test_request_loader_detects_owning_run_identity_drift(tmp_path, field):
    run, primitive, _, _ = write_runtime_interface_fixture(tmp_path)
    prepared = prepare_constant_effect_request(run, primitive, "mv")
    assert prepared["status"] == "prepared"
    if field in ("target_identity", "flow"):
        path = run / "run.json"
        data = json.loads(path.read_text())
        data["config"][field] = {"changed_fixture_identity": field}
        path.write_text(json.dumps(data))
    elif field == "dictionary":
        (run / "g0/dictionary.json").write_text(json.dumps({"centers": [[0., 1.]], "interface_fixture": True}))
    else:
        (run / "queries").mkdir(exist_ok=True)
        if field == "sources":
            data = [{"name": "changed-fixture-source", "files": [{"path": "not-a-loaded-model", "sha256": "fixture-only"}]}]
            (run / "queries/sources.json").write_text(json.dumps(data))
        else:
            (run / "queries/energy_anchor.json").write_text(json.dumps({"energy_kcal_mol": -1., "interface_fixture": True}))
    with pytest.raises(ValueError, match="身份|不一致"):
        load_constant_effect_request(prepared["request_path"])


def test_controlled_interface_fixture_still_requires_explicit_input_identity(tmp_path):
    run, primitive, _, _ = write_runtime_interface_fixture(tmp_path)
    data = json.loads(primitive.read_text())
    del data["input_identity"]
    primitive.write_text(json.dumps(data))
    result = prepare_constant_effect_request(run, primitive, "mv")
    assert result["status"] == "undecided"
    assert result["reason"] == "primitive_partition_input_identity_missing_or_mismatched"
