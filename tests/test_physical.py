import numpy as np
import math
import pytest
from scipy.optimize._numdiff import approx_derivative

from corrective_fusion.physical.dictionary import Dictionary
from corrective_fusion.physical.calibration import (CalibrationData, Candidate, RiskObjective, SearchGrid,
                                         fit_candidates, fit_newton, project_l1, EnergyObjective)
from corrective_fusion.physical.ablations import signed_stacking_tilt, zero_differences
from corrective_fusion.physical.constants import (fit_positive_controls, positive_constant_samples,
                                      certify_positive_constants, partition_calibration_pairs)
from corrective_fusion.physical.statistics import Interval, bounded_mean_interval, constant_interval
from corrective_fusion.physical.inference import ValidationSet, WeightRangeCertificate, build_validation_set, nested_adoption, stratified_risk
from corrective_fusion.physical.estimation import (stratified_estimate, deployment_interval, general_log_mean_interval,
                                       plan_sample_size, PRODUCTION_MENU, IndependentUniformLogLaw,
                                       regional_law_deployment_interval)
from corrective_fusion.physical.reference import (fit_control_coefficients, nested_control_estimate, RegionalLaw,
                                      finite_sample_functionals, enclose_population_laplace)


def source_energies(y):
    return np.column_stack((y[:, 0]**2+y[:, 1], y[:, 0]**2+0.7*y[:, 1],
                            y[:, 0]**2+np.sin(y[:, 1]), 0.8*y[:, 0]**2+y[:, 1]))


def make_dictionary(seed=11):
    rng = np.random.default_rng(seed)
    y = rng.uniform(-1, 1, (256, 2))
    return Dictionary.fit(y, source_energies(y), np.full(256, -np.log(4)), np.zeros(256),
                          np.array([[-1, 1], [-1, 1]]), np.array([False, False]))


def make_data(y, offset=10000, role="calibration"):
    y = np.asarray(y)
    return CalibrationData(y, (y[:, 0] > 0).astype(int), -np.sum(y*y, axis=1),
                           np.full(len(y), -np.log(4)), np.zeros(len(y)), source_energies(y),
                           np.arange(len(y))+offset, role)


def test_real_dictionary_has_128_rbf_shared_temperature_scale_and_partial_parity():
    dictionary = make_dictionary()
    data = make_data(np.random.default_rng(2).uniform(-1, 1, (20, 2)))
    full = dictionary.transform(data.y, data.source_u, data.log_pre, data.log_jac, data.region, source=3)
    assert full.shape == (20, 132)
    assert dictionary.center_y.shape == (128, 2)
    partial = dictionary.transform_partial(data.y, {j: data.source_u[:, j] for j in (0, 1, 2, 3)},
                                           data.log_pre, data.log_jac, data.region, source=3)
    np.testing.assert_allclose(full, partial, atol=1e-14)
    ss = Candidate("ss", np.zeros(130), source=3)
    assert ss.required_sources() == (3,)
    assert Candidate("mv", np.zeros(132), source=3, variant="mv").required_sources() == (0, 1, 2, 3)
    with pytest.raises(ValueError, match="128"):
        Dictionary.fit(data.y, data.source_u, data.log_pre, data.log_jac, dictionary.bounds, dictionary.periodic, centers=8)


def test_calibration_gradient_hessian_and_projected_solver():
    rng = np.random.default_rng(1)
    phi, bank = rng.uniform(-0.8, 0.8, (32, 132)), rng.uniform(-0.8, 0.8, (64, 132))
    region, br = np.arange(32) % 2, np.arange(64) % 2
    objective = RiskObjective(phi, region, rng.normal(0, 0.2, 32), bank, br, 3/8, 0.1)
    alpha = rng.normal(0, 0.001, 132)
    value, gradient, hessian = objective.evaluate(alpha)
    numerical = approx_derivative(lambda a: objective.evaluate(a, False), alpha).ravel()
    np.testing.assert_allclose(gradient, numerical, atol=2e-9, rtol=2e-6)
    numerical_hessian = approx_derivative(lambda a: objective.evaluate(a)[1], alpha)
    np.testing.assert_allclose(hessian, numerical_hessian, atol=2e-8, rtol=2e-6)
    assert np.linalg.eigvalsh(hessian).min() >= -1e-12
    shifted = RiskObjective(phi, region, objective.log_weights+1000, bank, br, 3/8, .1)
    np.testing.assert_allclose(shifted.evaluate(alpha)[0], value, atol=1e-12)
    np.testing.assert_allclose(shifted.evaluate(alpha)[1], gradient, atol=1e-12)
    fitted, report = fit_newton(objective, 132)
    assert np.abs(fitted).sum() <= 2+1e-12
    assert report["steps"] <= 12 and report["backtracks"] <= 96
    assert objective.evaluate(fitted, False) <= objective.evaluate(np.zeros(132), False)+1e-12
    np.testing.assert_allclose(project_l1(np.array([3., -2., 1.])), [1.5, -0.5, 0])


def test_l1_projection_is_machine_feasible_for_132_dimensional_counterexample():
    from fractions import Fraction
    vector = np.random.default_rng(530).normal(size=132)
    projected = project_l1(vector)
    assert math.fsum(abs(projected)) <= 2
    assert sum((Fraction.from_float(abs(float(x))) for x in projected), Fraction(0)) <= 2
    np.testing.assert_array_equal(project_l1(projected), projected)


def test_complete_paper_grid_and_per_fold_recovery(tmp_path):

    dictionary = make_dictionary()
    y = np.vstack((np.tile([-0.3, 0.2], (16, 1)), np.tile([0.3, 0.2], (16, 1))))
    cal, bank = make_data(y), make_data(y, 20000, "optimization_bank")
    result, audit = fit_candidates(cal, dictionary, bank, [0.5, 0.5], checkpoint_path=tmp_path/"search")
    assert audit["paper_grid"] and audit["grid_size"] == 756
    assert audit["attempted_fits"] == 6050 == audit["executed_fits"]
    assert result["ss"].alpha.shape == (130,) and result["mv"].alpha.shape == (132,)
    resumed, second = fit_candidates(cal, dictionary, bank, [0.5, 0.5], checkpoint_path=tmp_path/"search")
    assert second["executed_fits"] == 0 and second["reused_fits"] == 6050
    np.testing.assert_array_equal(resumed["mv"].alpha, result["mv"].alpha)
    cal.log_f = cal.log_f+0.001
    with pytest.raises(ValueError, match="输入变化"):
        fit_candidates(cal, dictionary, bank, [0.5, 0.5], checkpoint_path=tmp_path/"search")


def test_betting_bounds_endpoints_range_violation_and_positive_constants():
    ci = bounded_mean_interval(np.linspace(0, 1, 100), 0, 1, 0.05)
    assert ci.low < 0.5 < ci.high
    assert bounded_mean_interval(np.zeros(16), 0, 1).low == 0
    assert bounded_mean_interval(np.ones(16), 0, 1).high == 1
    tiny = bounded_mean_interval(np.full(16, 1e-250), 0, 1)
    assert 0 < tiny.low < 1e-250 < tiny.high
    with pytest.raises(ValueError, match="范围证书"):
        bounded_mean_interval([1.1, 0.2], 0, 1)
    rng = np.random.default_rng(10)
    def bank(n):
        u = rng.uniform(0.001, 0.999, (n, 2))
        y = np.stack((u[:, 1], 1-u[:, 1]), axis=1)
        region = (y >= 0.5).astype(int)
        inside = np.stack(((y > .125) & (y < .375), (y > .625) & (y < .875)), axis=-1)
        return np.zeros((n, 2, 0)), region, np.zeros((n, 2)), u, inside
    opt, cert = bank(128), bank(256)
    control = fit_positive_controls(*opt, [0.25, 0.25], 1.0, np.zeros(0), exact_volumes=("1/4", "1/4"))
    T, low, high = positive_constant_samples(*cert, [0.25, 0.25], 1.0, np.zeros(0), control)
    assert np.all(T >= low) and np.all(T <= high)
    result = certify_positive_constants(T, low, high, delta=.01, controls=control)
    assert all(interval.low < .5 < interval.high for interval in result.intervals)
    np.testing.assert_allclose(T[:, 0], T[:, 1], atol=1e-15)


def test_pair_partition_consumes_dictionary_pair_whole():
    region = np.array([[0, 1], [0, -1], [0, 1], [1, 0], [0, 1], [0, 1], [0, 1], [0, 1]])
    split = partition_calibration_pairs(region, dictionary_size=4, first_proposals=16)
    assert split["dictionary_pair_stop"] == 3
    assert split["optimization_pair_slice"] == (3, 5)
    assert split["certificate_pair_slice"] == (5, 8)


def test_nested_multiview_can_rescue_unadopted_single_source():
    exact = lambda x: Interval(x, x)
    candidates = {name: Candidate(name, np.zeros(0)) for name in ("base", "ss", "mv")}
    joint = ValidationSet((exact(1), exact(1)),
                          {"base": (exact(1.2), exact(1.2)), "ss": (exact(1.2), exact(1.2)), "mv": (exact(1.02), exact(1.02))},
                          (exact(.5), exact(.5)), {name: (exact(.5), exact(.5)) for name in candidates}, {name: .5 for name in candidates})
    adopted = nested_adoption(candidates, joint)
    assert adopted["baseline"] == "base" and adopted["multiview"] == "mv"
    assert nested_adoption(candidates, None)["status"] == "validation_unresolved"
    assert stratified_risk([.5, .5], [.3, .3], .5) == pytest.approx(.05)


def test_validation_costs_are_measured_by_actual_candidate():
    dictionary = make_dictionary()
    y = np.r_[np.tile([-.3, .2], (16, 1)), np.tile([.3, .2], (16, 1))]
    data = make_data(y, role="validation")
    candidates = {"base": Candidate("base", np.zeros(0)), "ss": Candidate("ss", np.zeros(130)),
                  "mv": Candidate("mv", np.zeros(132), variant="mv")}
    masses = {name: (Interval(.49, .51), Interval(.49, .51)) for name in candidates}
    missing = build_validation_set(data, dictionary, candidates, masses, range_certificate=None)
    assert missing.status == "missing_range_certificate" and missing.timings["common"] > 0
    certificate = WeightRangeCertificate([[-2, 2], [-2, 2]], "test_analytic", "解析测试范围")
    joint = build_validation_set(data, dictionary, candidates, masses, range_certificate=certificate)
    assert all(joint.timings["per_candidate"][name] > 0 for name in candidates)
    assert joint.timings["raw_I"] > 0
    result = nested_adoption(candidates, joint)
    assert result["comparison_seconds"]["ss_vs_base"] > 0
    assert result["decision_common_seconds"] >= 0


def test_stratified_terminal_constant_density_and_general_interval():
    region = np.tile([0, 0, 0, 1, 1, 1, 1, 1], 8)
    log_f = np.where(region == 0, np.log(2), 0.)
    result = stratified_estimate(log_f, np.zeros(64), np.zeros((64, 0)), region, np.zeros(0), [.4, .6], k=3)
    assert result["population"] == pytest.approx(.8/1.4)
    assert result["free_energy"] == pytest.approx(-.59616*np.log(.8/.6))
    ci = deployment_interval(result["log_raw_weights"], region, Interval(np.log(.4/.6), np.log(.4/.6)), oscillations=[0, 0], certificate_id="analytic_constant")
    assert ci["half_width"] < 1e-12
    missing = deployment_interval(result["log_raw_weights"], region, Interval(0, 0))
    assert np.isinf(missing["half_width"])
    bad = region.copy(); bad[[0, 3]] = bad[[3, 0]]
    with pytest.raises(ValueError, match="顺序"):
        stratified_estimate(log_f, np.zeros(64), np.zeros((64, 0)), bad, np.zeros(0), [.4, .6], k=3)
    log_ci, diagnostics = general_log_mean_interval(np.linspace(-.1, .1, 64), .2)
    assert log_ci.low < 0.01 < log_ci.high and diagnostics["branch"] == "mixed"


def test_regional_law_requires_certificate_and_retains_cv_on_failure():
    law = IndependentUniformLogLaw((.1,), "independent_uniform_test", "解析构造，仅验证数学算子", 16)
    cv = np.r_[np.linspace(-.1, .1, 16), np.linspace(-.1, .1, 16)]
    cr = np.repeat([0, 1], 16)
    exact = (Interval(.5, .5), Interval(.5, .5))
    result = regional_law_deployment_interval(cv, cr, [], [], exact, exact, Interval(0, 0), alpha_norm=0, law=law, production_failed=True)
    assert result["status"] == "stored_CV_anchor" and np.isfinite(result["half_width"])


def test_reference_nested_control_and_finite_n_laplace():
    rng = np.random.default_rng(3)
    hp = rng.uniform(0, 1, (64, 2)); gp = 2*hp+3
    b = fit_control_coefficients(gp, hp)
    np.testing.assert_allclose(b, 2)
    h = rng.uniform(0, 1, (1024, 2)); g = 2*h[:128]+3
    estimate = nested_control_estimate(g, h, b)
    np.testing.assert_allclose(estimate["estimate"], 2*h.mean(axis=0)+3)
    lc, lo = RegionalLaw(np.array([.4]), np.array([1.])), RegionalLaw(np.array([.6]), np.array([1.]))
    functionals = finite_sample_functionals(lc, lo, 4, 4, .4, .6)
    assert abs(functionals["population_mse"]) < 1e-12
    assert abs(functionals["free_energy_bias"]) < 1e-8
    assert abs(functionals["free_energy_mse"]) < 1e-8
    assert PRODUCTION_MENU[-2:] == (3072, 4096)


def test_energy_fit_uses_hf_measure_and_signed_stacking_is_exact():
    rng = np.random.default_rng(30)
    phi = rng.uniform(-1, 1, (32, 132))
    residual = rng.normal(0, 1, 32)
    log_weights = np.linspace(-3, 3, 32)
    objective = EnergyObjective(phi, residual, log_weights, .1)
    alpha = rng.normal(0, .001, 132)
    gradient = objective.evaluate(alpha)[1]
    np.testing.assert_allclose(gradient, approx_derivative(lambda a: objective.evaluate(a, False), alpha).ravel(), atol=1e-8)
    weights = np.exp(log_weights)/np.exp(log_weights).sum()
    expected = weights @ ((residual-weights @ residual)**2)
    assert objective.evaluate(np.zeros(132), False) == pytest.approx(expected)
    np.testing.assert_allclose(signed_stacking_tilt(phi, alpha), phi @ alpha, atol=1e-15)
    frozen = Candidate("mv", alpha.copy(), k=3, variant="mv", n_star=768)
    ablated = zero_differences(frozen)
    assert ablated.k == 3 and ablated.n_star == 768 and np.all(ablated.alpha[-2:] == 0)
    np.testing.assert_array_equal(frozen.alpha, alpha)


def test_finite_sample_functionals_against_exact_enumeration():
    from scipy.stats import binom
    lc = RegionalLaw(np.array([.2, .8]), np.array([.5, .5]))
    lo = RegionalLaw(np.array([.4, 1.]), np.array([.5, .5]))
    actual = finite_sample_functionals(lc, lo, 2, 2, .5, .7)
    expected = np.zeros(3)
    for i in range(3):
        for j in range(3):
            x, y = .2+.3*i, .4+.3*j
            probability = binom.pmf(i, 2, .5)*binom.pmf(j, 2, .5)
            error_f = -.59616*np.log(x/y)+.59616*np.log(.5/.7)
            expected += probability*np.array([(x/(x+y)-.5/1.2)**2, error_f, error_f**2])
    np.testing.assert_allclose([actual["population_mse"], actual["free_energy_bias"], actual["free_energy_mse"]], expected, atol=1e-10)


@pytest.mark.parametrize("rare_log_weight,expected_nstar", [(0., 128), (12., None)])
def test_sample_size_planning_distinguishes_success_and_no_qualifying_menu(rare_log_weight, expected_nstar):

    region = np.repeat([0, 1], 128)
    log_v = np.zeros(256)
    log_v[[0, 128]] = rare_log_weight
    data = CalibrationData(np.zeros((256, 1)), region, log_v, np.zeros(256),
        np.zeros(256), np.zeros((256, 4)), np.arange(256)).validate()
    base = Candidate("base", np.empty(0), k=4, variant="base")
    result = plan_sample_size(base, data, None, [Interval(.5, .5)] * 2,
        [Interval(.5, .5)] * 2, molecule="F1", calibration_log_ratio_radius=0.)
    assert result["n_star"] == expected_nstar
    assert [row["n"] for row in result["rows"]] == list(PRODUCTION_MENU)
    if expected_nstar is None:
        assert result["status"] == "no_nstar"
        assert all(not row["qualifies"] for row in result["rows"])
        assert result["rows"][-1]["mse_plan"] > 4e-4
    else:
        assert result["status"] == "ok" and result["rows"][0]["qualifies"]
