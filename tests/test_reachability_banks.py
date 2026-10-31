from fractions import Fraction

import numpy as np
import pytest

from corrective_fusion.mechanism.intervals import Interval as I
from corrective_fusion.physical.constants import fit_positive_controls, positive_constant_samples, certify_positive_constants
from corrective_fusion.reachability.banks import (JointPairCell, JointPairPartition, PositiveBankRecipe,
                                      pair_residual_enclosure, replay_positive_bank)


VOLUME = Fraction(1, 1024)


def partition(mode="complementary", *, unknown_density_upper=False):
    v = float(VOLUME)
    if mode == "complementary":
        edges = [0., v, .5, 1 - v, 1.]
        mapping = lambda u: u
    else:
        edges = [0., v / 2, .25, (1 - v) / 2, .5, (1 + v) / 2, .75, 1 - v / 2, 1.]
        mapping = lambda u: 2 * min(u, 1 - u)
    cells = []
    for index, (low, high) in enumerate(zip(edges[:-1], edges[1:])):
        midpoint = (low + high) / 2
        y = [mapping(midpoint), mapping(1 - midpoint)]
        regions = tuple((0 if value < .5 else 1,) for value in y)
        inside = tuple((I(float(value < v), float(value < v)),
                        I(float(value > 1 - v), float(value > 1 - v))) for value in y)
        cells.append(JointPairCell((I(low, high),), regions,
            (I(0., np.inf if unknown_density_upper else 0.),) * 2,
            (I(0., 0.),) * 2, inside, cell_id=f"cell-{index}"))
    return JointPairPartition(tuple(cells), f"analytic-{mode}",
        {"purpose": "controlled_uniform_mapping", "map": mode})


def raw_uniforms(u, mode="complementary"):
    u = np.asarray(u)
    pair = np.stack([u[:, 0], 1 - u[:, 0]], axis=1)
    y = pair if mode == "complementary" else 2 * np.minimum(pair, 1 - pair)
    region = (y >= .5).astype(int)
    inside = np.stack([y < float(VOLUME), y > 1 - float(VOLUME)], axis=-1)
    return np.empty((*pair.shape, 0)), region, np.zeros(pair.shape), u, inside


def test_uniform_cells_require_complete_joint_probability_and_antithetic_consistency():
    complete = partition()
    assert complete.coverage()["covered_probability"] == "1"
    with pytest.raises(ValueError, match="整个 Uniform"):
        JointPairPartition(complete.cells[:-1], "missing-tail", {"fixture": True})
    with pytest.raises(ValueError, match="重叠"):
        JointPairPartition(complete.cells + complete.cells[:1], "doubled", {"fixture": True})
    first = complete.cells[0]
    invalid = JointPairCell(first.box, ((0,), (0,)), first.log_pre, first.tilt,
        ((I(0, 0), I(0, 0)), (I(0, 0), I(0, 0))))
    with pytest.raises(ValueError, match="互换关系"):
        JointPairPartition((invalid,) + complete.cells[1:], "wrong-pair", {"fixture": True})


def test_same_marginals_do_not_determine_antithetic_bank_support():
    recipe = PositiveBankRecipe(1, (VOLUME, VOLUME), I(0, 0))
    paired = replay_positive_bank(partition(), recipe, prefixes=(8, 16, 32, 64, 128), delta=.01)
    same = replay_positive_bank(partition("same_region"), recipe, prefixes=(8, 16, 32, 64, 128), delta=.01)
    support_pair = [min(row[r].lo for row in paired["mathematical_cell_T_bounds"]) for r in (0, 1)]
    support_same = [min(row[r].lo for row in same["mathematical_cell_T_bounds"]) for r in (0, 1)]
    assert min(support_pair) > .48
    assert max(support_same) < .001
    assert paired["coverage"]["antithetic_points_kept_joint"]
    assert not paired["inference_eligible"]


@pytest.mark.parametrize("mode", ["complementary", "same_region"])
def test_interval_controls_T_and_all_look_endpoints_contain_actual_native_computation(mode):
    p = partition(mode)
    recipe = PositiveBankRecipe(1, (VOLUME, VOLUME), 0.)
    prefixes = (8, 16, 32, 64, 128)
    bound = replay_positive_bank(p, recipe, prefixes=prefixes, delta=.01)
    rng = np.random.default_rng(502)
    optimization = raw_uniforms(rng.uniform(size=(64, 1)), mode)
    controls = fit_positive_controls(*optimization, [float(VOLUME)] * 2, 1., np.empty(0), exact_volumes=(VOLUME, VOLUME))
    for axis in range(controls.uniform_dimension):
        for region in (0, 1):
            assert bound["controls"]["coefficients"][axis][region].contains(controls.coefficients[axis, region])
            assert bound["controls"]["shrinkage"][region].contains(controls.shrinkage[region])
    uniforms = rng.uniform(size=(prefixes[-1], 1))
    raw = raw_uniforms(uniforms, mode)
    values, lower, upper = positive_constant_samples(*raw, [float(VOLUME)] * 2, 1., np.empty(0), controls)
    for i, u in enumerate(uniforms[:, 0]):
        index = next(j for j, cell in enumerate(p.cells) if cell.box[0].lo < u < cell.box[0].hi)
        assert all(bound["cell_T_bounds"][index][r].contains(values[i, r]) for r in (0, 1))
    for count, look in zip(prefixes, bound["looks"]):
        actual = certify_positive_constants(values[:count], lower, upper, delta=.01, controls=controls)
        for region in (0, 1):
            assert look["mean_bounds"][region].contains(actual.estimates[region])
            assert look["ci_lower_bounds"][region].contains(actual.intervals[region].low)
            assert look["ci_upper_bounds"][region].contains(actual.intervals[region].high)
        assert "numerically_unresolved_outer_bound" in look["possible_status"]


def test_unknown_flow_density_upper_is_not_replaced_by_finite_cap():
    p = partition(unknown_density_upper=True)
    recipe = PositiveBankRecipe(1, (VOLUME, VOLUME), I(0., 2.))
    result = replay_positive_bank(p, recipe, prefixes=(8, 16, 32, 64, 128), delta=.01)
    assert result["status"] == "enclosed"
    assert all(np.isfinite([value.lo, value.hi]).all() and value.lo > 0
               for row in result["cell_T_bounds"] for value in row)


def test_positive_inner_box_cannot_disappear_from_the_entire_uniform_partition():
    original = partition()
    cells = tuple(JointPairCell(cell.box, cell.regions, cell.log_pre, cell.tilt,
        ((I(0., 0.), I(0., 0.)),) * 2, cell.cell_id) for cell in original.cells)
    p = JointPairPartition(cells, "missing-inner-box", {"fixture": True})
    with pytest.raises(ValueError, match="精确积分"):
        replay_positive_bank(p, PositiveBankRecipe(1, (VOLUME, VOLUME), 0.), prefixes=(8, 16, 32, 64, 128), delta=.01)


def test_selected_input_boxes_are_never_labelled_full_uniform_coverage():
    p = partition()
    result = replay_positive_bank(p, PositiveBankRecipe(1, (VOLUME, VOLUME), 0.),
        prefixes=(2, 4, 8, 16, 32), delta=.01,
        optimization_cells=[1] * 8, certificate_cells=[1] * 32)
    assert result["scope"] == "specified_input_boxes"
    assert not result["inference_eligible"]


def test_ci_uses_actual_positive_structure_width_even_when_observation_range_is_narrow():
    p = partition()
    bound = replay_positive_bank(p, PositiveBankRecipe(1, (VOLUME, VOLUME), 0.),
        prefixes=(8, 16, 32, 64, 128), delta=.01)
    assert bound["looks"][0]["mathematical_eb_radius_bounds"][0].hi > .1
    assert bound["structural_upper_bounds"][0].hi - bound["structural_lower_bounds"][0].lo > .99
    assert max(row[0].hi for row in bound["mathematical_cell_T_bounds"]) - min(row[0].lo for row in bound["mathematical_cell_T_bounds"]) < .011


def test_raw_tilt_bound_cannot_exceed_L1_contract():
    p = partition()
    cell = p.cells[1]
    invalid = JointPairCell(cell.box, cell.regions, cell.log_pre, (I(3, 4),) * 2, cell.inside_boxes)
    with pytest.raises(ValueError, match="L1"):
        pair_residual_enclosure(invalid, PositiveBankRecipe(1, (VOLUME, VOLUME), I(0., 2.)))


def test_unknown_control_coefficients_cover_nonzero_tilts_and_norm_range():
    norm = I(.2, 1.2)
    original = partition()
    cells = tuple(JointPairCell(cell.box, cell.regions, cell.log_pre,
        (norm * (2 * cell.box[0] - 1), norm * (1 - 2 * cell.box[0])), cell.inside_boxes,
        cell.cell_id, cell.exact_box) for cell in original.cells)
    p = JointPairPartition(cells, "variable-norm", {"fixture": "known-linear-feature"})
    bound = replay_positive_bank(p, PositiveBankRecipe(1, (VOLUME, VOLUME), norm),
        prefixes=(8, 16, 32, 64, 128), delta=.01)
    rng = np.random.default_rng(607)
    optimization_u = rng.uniform(size=(64, 1))
    certificate_u = rng.uniform(size=(128, 1))
    def raw(u):
        _, region, log_pre, uniform, inside = raw_uniforms(u)
        pair = np.stack([u[:, 0], 1 - u[:, 0]], axis=1)
        return (2 * pair - 1)[..., None], region, log_pre, uniform, inside
    for alpha in (.2, .7, 1.2):
        controls = fit_positive_controls(*raw(optimization_u), [float(VOLUME)] * 2, 1., np.array([alpha]), exact_volumes=(VOLUME, VOLUME))
        values, _, _ = positive_constant_samples(*raw(certificate_u), [float(VOLUME)] * 2, 1., np.array([alpha]), controls)
        for i, u in enumerate(certificate_u[:, 0]):
            index = next(j for j, cell in enumerate(p.cells) if cell.box[0].lo < u < cell.box[0].hi)
            assert all(bound["cell_T_bounds"][index][r].contains(values[i, r]) for r in (0, 1))
        for region in (0, 1):
            assert bound["controls"]["coefficients"][0][region].contains(controls.coefficients[0, region])
            assert bound["controls"]["shrinkage"][region].contains(controls.shrinkage[region])


def test_nonrepresentable_mixture_boundary_uses_exact_volume_not_overlapping_float_boxes():
    boundary = 1 - Fraction.from_float(.02)
    rounded = float(boundary)
    floor = np.nextafter(rounded, -np.inf) if Fraction.from_float(rounded) > boundary else rounded
    ceiling = np.nextafter(rounded, np.inf) if Fraction.from_float(rounded) < boundary else rounded
    raw = dict(regions=((-1, 0, 1),) * 2, log_pre=(I(0, 0),) * 2,
               tilt=(I(0, 0),) * 2, inside_boxes=((I(0, 1), I(0, 1)),) * 2)
    first = JointPairCell((I(0, ceiling),), exact_box=((0, boundary),), **raw)
    second = JointPairCell((I(floor, 1),), exact_box=((boundary, 1),), **raw)
    assert first.box[0].hi > second.box[0].lo
    p = JointPairPartition((first, second), "native-mixture", {"fixture": "exact-mixture-boundary"})
    assert sum(cell.volume for cell in p.cells) == 1
    assert p.cells[0].volume == boundary
    assert p.cells[1].volume == Fraction.from_float(.02)
    assert all(cell.quadratic()[0].contains(float((point - Fraction(1, 2)) ** 2 - Fraction(1, 12)))
               for cell in p.cells for point in cell.exact_box[0])
    wrong = I(0, floor) if floor < boundary else I(ceiling, 1)
    exact = ((0, boundary),) if floor < boundary else ((boundary, 1),)
    with pytest.raises(ValueError, match="未向外包含"):
        JointPairCell((wrong,), exact_box=exact, **raw)


def test_exact_box_gap_is_not_hidden_by_float_outer_ranges():
    raw = dict(regions=((-1, 0, 1),) * 2, log_pre=(I(0, 0),) * 2,
               tilt=(I(0, 0),) * 2, inside_boxes=((I(0, 1), I(0, 1)),) * 2)
    first = JointPairCell((I(0, 1),), exact_box=((0, Fraction(1, 2)),), **raw)
    second = JointPairCell((I(0, 1),), exact_box=((Fraction(3, 4), 1),), **raw)
    with pytest.raises(ValueError, match="整个 Uniform"):
        JointPairPartition((first, second), "gap", {"fixture": "gap"})


def test_native_allowed_micro_negative_residual_is_not_truncated_away():
    from corrective_fusion.physical.constants import _positive_residual
    radius = .17488974471485252
    volume = 4.164710221241962e-06
    log_pre = 8.476840854069577
    inner = volume / 1024
    inside = np.zeros((1, 2, 2), bool)
    inside[0, 0, 0] = True
    native = _positive_residual(np.ones((1, 2, 1)), np.array([[0, 1]]),
        np.full((1, 2), log_pre), np.array([[.15]]), inside,
        [inner, inner], volume, np.array([radius]))[0][0, 0]
    assert native < 0
    cell = JointPairCell((I(.1, .2),), ((0,), (1,)), (I(log_pre, log_pre),) * 2,
        (I(radius, radius),) * 2, ((I(1, 1), I(0, 0)), (I(0, 0), I(0, 0))))
    bounds = pair_residual_enclosure(cell, PositiveBankRecipe(volume, (inner, inner), radius))
    assert bounds["Y"][0].contains(native)


def test_native_dot_roundoff_below_exact_structure_bound_is_retained():
    from corrective_fusion.reachability.banks import _t_enclosure
    rng = np.random.default_rng(102)
    for dimension in (1, 4, 16, 32, 64, 128, 256):
        rng.uniform(.9, .99, size=(200, 64, dimension))
    for _ in range(64):
        u = rng.uniform(.9, .99, size=(64, 1024))
    controls = fit_positive_controls(np.empty((64, 2, 0)), np.tile([0, 1], (64, 1)),
        np.zeros((64, 2)), u, np.zeros((64, 2, 2), bool), [float(VOLUME)] * 2,
        1., np.empty(0), exact_volumes=(VOLUME, VOLUME))
    final_u = np.full((2, 1024), np.nextafter(1., 0.))
    native = positive_constant_samples(np.empty((2, 2, 0)), np.ones((2, 2), int),
        np.zeros((2, 2)), final_u, np.zeros((2, 2, 2), bool), [float(VOLUME)] * 2,
        1., np.empty(0), controls)[0][0, 0]
    recipe = PositiveBankRecipe(1, (VOLUME, VOLUME), 0.)
    assert native < (recipe.fields()[1][0] / 2).lo
    cell = JointPairCell((I(np.nextafter(1., 0.), 1.),) * 1024, ((1,), (1,)),
        (I(0, 0),) * 2, (I(0, 0),) * 2, ((I(0, 0), I(0, 0)),) * 2)
    coefficients = tuple(tuple(I(value, value) for value in row) for row in controls.coefficients)
    shrinkage = tuple(I(value, value) for value in controls.shrinkage)
    assert _t_enclosure(cell, recipe, coefficients, shrinkage)[0].contains(native)


def test_native_wrapped_failure_and_continuous_boundary_scope_are_explicit():
    result = replay_positive_bank(partition(), PositiveBankRecipe(1, (VOLUME, VOLUME), 0.),
        prefixes=(8, 16, 32, 64, 128), delta=.01)
    assert "incompatible_certificate" in result["looks"][0]["possible_status"]
    assert result["coverage"]["boundary_contract"] == "continuous_uniform_zero_measure_boundaries"
    assert not result["coverage"]["native_discrete_uniform_coverage_proved"]
    assert "eb_radius_bounds" not in result["looks"][0]
