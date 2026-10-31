from types import SimpleNamespace
import numpy as np
import pytest

from corrective_fusion.physical.statistics import Interval


def test_negative_second_moment_set_is_not_zero_risk():
    from corrective_fusion.panel_workflow import _risk_interval
    reference = {
        "labels": ["I/0", "I/1", "K/g0/mv/0", "K/g0/mv/1"],
        "integral_intervals": [Interval(.5, .5), Interval(.5, .5), Interval(.1, .1), Interval(.1, .1)],
    }
    assert _risk_interval(reference, "g0/mv", 4) is None


def _laplace_fixture(inconsistent=False, incompatible_status=False):
    from corrective_fusion.reference_workflow import _kernel_specifications
    state = SimpleNamespace(identifier="s", alpha=np.zeros(0), masses=np.ones(2),
                            candidate=SimpleNamespace(k=4, n_star=8))
    frozen = {"endpoints": {"s": [8]}, "mse_nodes": [1e-6, .01, 1., 100.],
              "log_nodes": [.001, .1, 1., 10.], "regional_scales": [1., 1.]}
    specs = _kernel_specifications([state], frozen)
    intervals = []
    for spec in specs:
        value = np.exp(-spec["t"]/(spec["n_region"]*spec["scale"]))
        if inconsistent and spec["kind"] == "mse" and spec["order"] >= 2:
            value *= .1
        status = "incompatible_reference_set" if incompatible_status else "ok"
        intervals.append(Interval(value, value, status))
    return state, frozen, specs, intervals


def test_impossible_laplace_moments_do_not_produce_certified_zero_mse():
    from corrective_fusion.reference_workflow import _auxiliary_bounds
    state, frozen, specs, intervals = _laplace_fixture(inconsistent=True)
    try:
        result = _auxiliary_bounds([state], [state], frozen, specs, intervals,
                                   [Interval(1, 1), Interval(1, 1)], {"log_v_bounds": [[0, 0], [0, 0]]}, .59616)
    except (ValueError, RuntimeError, AssertionError):
        return
    row = result["s"]["8"]
    assert row["status"] != "ok" or row["population_mse"].status != "ok"


def test_flagged_incompatible_kernel_set_cannot_be_upgraded_to_ok():
    from corrective_fusion.reference_workflow import _auxiliary_bounds
    state, frozen, specs, intervals = _laplace_fixture(incompatible_status=True)
    try:
        result = _auxiliary_bounds([state], [state], frozen, specs, intervals,
                                   [Interval(1, 1), Interval(1, 1)], {"log_v_bounds": [[0, 0], [0, 0]]}, .59616)
    except (ValueError, RuntimeError, AssertionError):
        return
    row = result["s"]["8"]
    assert row["status"] != "ok" or row["population_mse"].status != "ok"


def test_negative_laplace_remainder_is_incompatible_not_zero():
    from corrective_fusion.reference_workflow import _population_integral_enclosure
    zero = Interval(0, 0)
    try:
        interval = _population_integral_enclosure([.1, 1.], [zero, zero], [zero, zero],
            [Interval(.9, .9), zero], [Interval(-100, -100), zero], .5)
    except (ValueError, RuntimeError, AssertionError):
        return
    assert interval.status != "ok"


def test_pilot_freezing_rejects_reversed_positive_nodes():
    from corrective_fusion.reference_workflow import _freeze_laplace
    state = SimpleNamespace(identifier="s", candidate=SimpleNamespace(n_star=8, k=4))
    with pytest.raises((ValueError, RuntimeError)):
        _freeze_laplace(np.ones((4, 2)), {"production": 8, "reference_laplace_node_count": 4,
                                        "reference_laplace_min": 1., "reference_laplace_max": .001}, [state])


def test_runtime_upper_moments_compose_without_requiring_jensen_of_upper_bounds():
    from corrective_fusion.panel import exponential_time_moments, graph_time_upper
    mean_upper, second_upper = graph_time_upper([exponential_time_moments(1., 0.)])
    assert mean_upper >= 1 and second_upper >= 1
    loose_mean, tight_second = graph_time_upper([(10., 2.)])
    assert loose_mean >= 1 and tight_second >= 2


def test_laplace_kernel_cap_is_outward_for_original_floating_inputs():
    import mpmath as mp
    from corrective_fusion.reference_workflow import _kernel_bound
    state = SimpleNamespace(candidate=SimpleNamespace(k=4), alpha=np.zeros(0), masses=np.ones(2))
    spec = {"region": 0, "order": 3, "t": .1, "scale": .1, "n_region": 13}
    bound = _kernel_bound(spec, 1, state)
    with mp.workdps(100):
        exact_s = mp.mpf(spec["t"])/(spec["n_region"]*mp.mpf(spec["scale"]))
        exact_cap = 8*(3/(mp.e*exact_s))**3
        assert mp.mpf(bound) >= exact_cap
