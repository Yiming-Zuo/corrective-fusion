from fractions import Fraction as F
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from corrective_fusion.backends.coordinates import MolecularDomain
from corrective_fusion.examples import AnalyticDomain
from corrective_fusion.reachability.sampler import (
    UniformBox, split_uniform_box, uniform_partition_from_tree, validate_uniform_partition,
    enclose_antithetic_pair, classify_physical_box, _normal_cdf_bounds,
    _normal_quantile_bounds, _linear_intervals, _network_intervals,
    _spline_parameters, _rqs_interval, _softplus,
)
from corrective_fusion.mechanism.intervals import Interval as I
from corrective_fusion.sampling.flow import BoxSplineFlow
from corrective_fusion.sampling.rejection import FrozenBase
from test_backends import ammonia_record


def native_base(domain=None, layers=3):
    domain = domain or AnalyticDomain()
    flow = BoxSplineFlow(domain.lower, domain.upper, domain.periodic,
                         dict(layers=layers, bins=8, hidden=8, seed=19))
    return FrozenBase(flow, domain)


def test_rational_tree_covers_every_leaf_without_float_mass_loss():
    root = UniformBox.unit(3)
    leaves = uniform_partition_from_tree(root,
        {"axis": 0, "cut": "1/3", "left": None,
         "right": {"axis": 2, "cut": "2/7", "left": None, "right": None}})
    assert sum((box.volume for box in leaves), F(0)) == 1
    assert validate_uniform_partition(leaves)["covered_mass"] == "1"
    assert leaves[0].reflected().bounds[0] == (F(2, 3), F(1))
    with pytest.raises(ValueError, match="覆盖"):
        validate_uniform_partition(leaves[:-1])
    with pytest.raises(ValueError, match="重叠"):
        validate_uniform_partition((leaves[0], leaves[0]))
    with pytest.raises(ValueError, match="分割点"):
        split_uniform_box(root, 0, 1)
    with pytest.raises(ValueError, match="coverage|节点"):
        uniform_partition_from_tree(root, {"coverage": True})


def test_mixture_joint_branches_never_make_antithetic_points_independent():
    base = native_base()
    result = enclose_antithetic_pair(base, UniformBox.unit(base.uniform_dimension))
    assert [cell.branches for cell in result.cells] == [("wide", "flow"), ("flow", "flow"), ("flow", "wide")]
    weight = F.from_float(base.wide_weight)
    assert [cell.box.volume for cell in result.cells] == [weight, 1-2*weight, weight]
    assert sum((cell.box.volume for cell in result.cells), F(0)) == result.volume == 1
    assert result.to_dict()["pair_dependence"] == "same_U_box_and_exact_reflection"
    assert result.to_dict()["floating_program_totality"] != "certified"
    assert all(cell.regions[0] <= {-1, 0, 1} and cell.regions[1] <= {-1, 0, 1}
               for cell in result.cells)


def test_wide_affine_refinement_and_real_native_samples_are_enclosed():
    base = native_base()
    bounds = [(F(1, 1000), F(1, 100))] + [(F(2, 5), F(3, 5))] * base.dimension
    box = UniformBox(tuple(bounds))
    result = enclose_antithetic_pair(base, box)
    assert len(result.cells) == 1
    cell = result.cells[0]
    assert cell.branches == ("wide", "flow")
    span = base.upper-base.lower
    assert np.all(cell.physical_bounds[0, :, 1]-cell.physical_bounds[0, :, 0] < .21*span)
    rng = np.random.default_rng(341)
    lower, upper = np.array([[float(a), float(b)] for a, b in box.bounds]).T
    u = lower + (upper-lower)*rng.uniform(.001, .999, (40, box.dimension))
    pair = np.stack((u, 1-u), axis=1)
    y = base.map_uniform(pair.reshape(-1, box.dimension)).reshape(40, 2, base.dimension)
    assert np.all(y >= cell.physical_bounds[..., 0])
    assert np.all(y <= cell.physical_bounds[..., 1])
    for point in (0, 1):
        raw_regions = base.domain.region(y[:, point])
        assert set(raw_regions) <= cell.regions[point]
        logs = base.log_pre(y[:, point])
        assert np.all(logs >= cell.log_pre_bounds[point].lo)
    assert cell.proof["region_labels_supplied_by_caller"] is False


def test_linear_tail_inputs_remain_narrow_through_every_native_spline():
    base = native_base(layers=12)
    bounds = [(F(1, 4), F(1, 3))]
    bounds += [(F(1, 10000), F(1, 1000)) if not periodic else (F(2, 5), F(3, 5))
               for periodic in base.periodic]
    cell = enclose_antithetic_pair(base, UniformBox(tuple(bounds))).cells[0]
    assert cell.branches == ("flow", "flow")
    widths = cell.physical_bounds[:, ~base.periodic, 1]-cell.physical_bounds[:, ~base.periodic, 0]
    assert np.all(widths < .03*(base.upper-base.lower)[~base.periodic])
    rng = np.random.default_rng(2)
    box = np.array([[float(a), float(b)] for a, b in bounds])
    u = rng.uniform(box[:, 0], box[:, 1], (16, len(bounds)))
    actual = base.map_uniform(np.stack((u, 1-u), axis=1).reshape(-1, len(bounds)))
    actual = actual.reshape(16, 2, base.dimension)
    assert np.all(actual >= cell.physical_bounds[..., 0])
    assert np.all(actual <= cell.physical_bounds[..., 1])


def test_normal_quantile_brackets_are_verified_and_keep_unbounded_endpoints():
    for raw in (F(1, 1000), F(1, 10), F(1, 2), F(9, 10), F(999, 1000)):
        interval = _normal_quantile_bounds(raw)
        assert _normal_cdf_bounds(interval.lo).hi <= float(raw)
        assert _normal_cdf_bounds(interval.hi).lo >= float(raw)
        actual = float(torch.special.ndtri(torch.tensor(float(raw), dtype=torch.float64)))
        assert interval.contains(actual)
    assert _normal_quantile_bounds(F(0)).lo == -np.inf
    assert _normal_quantile_bounds(F(1)).hi == np.inf


def test_native_analytic_classification_is_exact_interior_and_keeps_boundary_branches():
    domain = AnalyticDomain()
    bounds = np.column_stack((domain.lower+.1*(domain.upper-domain.lower),
                              domain.upper-.1*(domain.upper-domain.lower)))
    bounds[5] = [-.2, .2]
    assert classify_physical_box(domain, bounds)["possible_regions"] == [0]
    bounds[5] = [2.1, 2.2]
    assert classify_physical_box(domain, bounds)["possible_regions"] == [1]
    bounds[5] = [1.5, 1.6]
    assert classify_physical_box(domain, bounds)["possible_regions"] == [0, 1]
    assert classify_physical_box(domain, bounds)["scope"] == "controlled_engineering_fixture"


def test_molecular_classification_uses_whole_box_geometry_not_corners():
    domain = MolecularDomain(ammonia_record())
    center = domain.reference_y
    bounds = np.column_stack((center-1e-8, center+1e-8))
    result = classify_physical_box(domain, bounds)
    assert result["possible_regions"] == [int(domain.region(center[None])[0])]
    assert result["rule"] == "molecular_interval_geometry"
    whole = classify_physical_box(domain, np.column_stack((domain.lower, domain.upper)))
    assert whole["possible_regions"] == [-1, 0, 1]


def test_unknown_transport_or_layer_cannot_inherit_native_certificate():
    base = native_base()
    class PretendBase(FrozenBase):
        pass
    pretend = PretendBase(base.flow, base.domain)
    with pytest.raises(TypeError, match="原生"):
        enclose_antithetic_pair(pretend, UniformBox.unit(base.uniform_dimension))
    base.flow.layers.append(torch.nn.Identity())
    with pytest.raises(TypeError, match="区间规则"):
        enclose_antithetic_pair(base, UniformBox.unit(base.uniform_dimension))


def test_changed_frozen_boundary_is_rejected_before_mapping():
    base = native_base()
    base.lower = base.lower.copy()
    base.lower[0] -= .1
    with pytest.raises(ValueError, match="边界不一致"):
        enclose_antithetic_pair(base, UniformBox.unit(base.uniform_dimension))


@pytest.mark.parametrize("change", ["tail_bound", "bin_width", "unconditional_width"])
def test_modified_native_layer_cannot_reuse_support_rule(change):
    base = native_base()
    if change == "tail_bound":
        base.flow.layers[0].bound = 7.
    elif change == "bin_width":
        base.flow.layers[0].spline.prqct.min_bin_width = .2
    else:
        base.flow.layers[0].spline.prqct.unconditional_transform.min_bin_width = .2
    with pytest.raises(ValueError, match="native 支撑|bin 约束"):
        enclose_antithetic_pair(base, UniformBox.unit(base.uniform_dimension))


def test_domain_subclass_does_not_inherit_analytic_legal_labels():
    class ChangedDomain(AnalyticDomain):
        def valid(self, y):
            return np.zeros(len(y), dtype=bool)
    domain = ChangedDomain()
    bounds = np.column_stack((domain.lower+.1*(domain.upper-domain.lower),
                              domain.upper-.1*(domain.upper-domain.lower)))
    bounds[5] = [-.1, .1]
    result = classify_physical_box(domain, bounds)
    assert result["possible_regions"] == [-1, 0, 1]
    assert result["scope"] == "unsupported_domain"


def test_linear_interval_endpoints_contain_exact_rational_dot_products():
    rng = np.random.default_rng(831)
    weight = rng.normal(size=(17, 64))*np.exp2(rng.integers(-10, 11, (17, 64)))
    bias = rng.normal(size=17)
    lower = rng.normal(size=64)
    upper = lower+rng.uniform(0, .2, 64)
    layer = torch.nn.Linear(64, 17).double()
    with torch.no_grad():
        layer.weight.copy_(torch.tensor(weight))
        layer.bias.copy_(torch.tensor(bias))
    result = _linear_intervals(layer, [I(a, b) for a, b in zip(lower, upper)])
    for row, offset, bound in zip(weight, bias, result):
        exact_low = F.from_float(float(offset))
        exact_high = F.from_float(float(offset))
        for coefficient, lo, hi in zip(row, lower, upper):
            exact_low += F.from_float(float(coefficient))*F.from_float(float(lo if coefficient >= 0 else hi))
            exact_high += F.from_float(float(coefficient))*F.from_float(float(hi if coefficient >= 0 else lo))
        assert F.from_float(bound.lo) <= exact_low <= exact_high <= F.from_float(bound.hi)


def test_native_periodic_residual_network_interval_contains_point_evaluations():
    base = native_base()
    network = next(layer.spline.prqct.transform_net for layer in base.flow.layers
                   if hasattr(layer, "spline") and layer.spline.prqct.transform_net.preprocessing is not None)
    assert network.preprocessing is not None
    generator = torch.Generator().manual_seed(14)
    with torch.no_grad():
        network.final_layer.weight.copy_(torch.randn(network.final_layer.weight.shape,
            dtype=torch.float64, generator=generator)*.01)
    lower = np.linspace(-.3, .1, network.initial_layer.in_features)
    upper = lower+.03
    bounds = _network_intervals(network, [I(a, b) for a, b in zip(lower, upper)])
    points = np.random.default_rng(7).uniform(lower, upper, (100, len(lower)))
    actual = network(torch.tensor(points)).detach().numpy()
    assert np.all(actual >= np.array([x.lo for x in bounds]))
    assert np.all(actual <= np.array([x.hi for x in bounds]))


@pytest.mark.parametrize("inverse", [False, True])
@pytest.mark.parametrize("tail", ["linear", "circular"])
def test_parameterized_rqs_boxes_cover_bins_tails_and_inverse(inverse, tail):
    from normflows.utils.splines import unconstrained_rational_quadratic_spline
    rng = np.random.default_rng(82)
    w, h, d = [rng.normal(size=count)*.2 for count in (8, 8, 9)]
    radius = .0001
    params = _spline_parameters([I(v-radius, v+radius) for v in w],
        [I(v-radius, v+radius) for v in h], [I(v-radius, v+radius) for v in d],
        bound=3., min_width=.001, min_height=.001, min_derivative=.001, tail=tail)
    for low, high in ((-3.1, -2.9), (-1.9, -1.8), (-.01, .01), (.9, 1.1), (2.9, 3.1)):
        enclosure, _ = _rqs_interval(I(low, high), params, bound=3., inverse=inverse)
        values = rng.uniform(low, high, (40, 1))
        widths = rng.uniform(w-radius, w+radius, (40, 1, 8))
        heights = rng.uniform(h-radius, h+radius, (40, 1, 8))
        derivatives = rng.uniform(d-radius, d+radius, (40, 1, 9))
        actual, _ = unconstrained_rational_quadratic_spline(torch.tensor(values), torch.tensor(widths),
            torch.tensor(heights), torch.tensor(derivatives), inverse=inverse, tails=[tail], tail_bound=3.)

        actual = torch.where(torch.abs(torch.tensor(values)) > 3., torch.tensor(values), actual).numpy()
        assert np.all(actual >= enclosure.lo)
        assert np.all(actual <= enclosure.hi)


def test_unknown_network_activation_does_not_receive_native_interval_rule():
    base = native_base()
    base.flow.layers[0].spline.prqct.transform_net.blocks[0].activation = torch.nn.Tanh()
    box = UniformBox(tuple((F(49, 100), F(51, 100)) for _ in range(base.uniform_dimension)))
    with pytest.raises(TypeError, match="激活"):
        enclose_antithetic_pair(base, box)


def test_forced_endpoint_recomputes_last_bin_width_and_height():
    logits = np.r_[np.zeros(7), -100.]
    params = _spline_parameters([I(v, v) for v in logits], [I(v, v) for v in logits],
        [I(0., 0.)] * 9, bound=3., min_width=.001, min_height=.001, min_derivative=.001, tail="linear")
    probabilities = torch.softmax(torch.tensor(logits), dim=-1)
    widths = .001+(1-.001*8)*probabilities
    knots = torch.cat((torch.zeros(1, dtype=torch.float64), torch.cumsum(widths, dim=-1)))*6-3
    knots[0], knots[-1] = -3., 3.
    native_last = float(knots[-1]-knots[-2])
    assert params[2][-1].contains(native_last)
    assert params[3][-1].contains(native_last)


def test_native_softplus_threshold_and_its_crossing_are_enclosed():
    assert _softplus(I(21., 21.)).contains(21.)
    crossing = _softplus(I(19.9999999999, 20.0000000001))
    probes = torch.tensor([19.9999999999, 20., 20.00000000005, 20.0000000001], dtype=torch.float64)
    actual = torch.nn.functional.softplus(probes).numpy()
    assert np.all(actual >= crossing.lo) and np.all(actual <= crossing.hi)


@pytest.mark.skipif(not os.environ.get("CF_FROZEN_FLOW_VALIDATION"),
                    reason="显式指定既有冻结flow，验证时不启动训练")
def test_existing_trained_demo_has_positive_mass_same_region_pair_box():
    source = Path(os.environ["CF_FROZEN_FLOW_VALIDATION"])
    flow = BoxSplineFlow.load(source)
    base = FrozenBase(flow, AnalyticDomain())
    assert flow.config.layers == 12 and flow.config.hidden == 256
    box = UniformBox(tuple((F(4999, 10000), F(5001, 10000)) for _ in range(base.uniform_dimension)))
    result = enclose_antithetic_pair(base, box)
    assert result.volume == F(1, 78125000000000000000000000)
    assert len(result.cells) == 1
    cell = result.cells[0]
    assert cell.branches == ("flow", "flow")
    assert cell.regions == (frozenset((1,)), frozenset((1,)))
    assert np.all(cell.physical_bounds[:, 5, 0] > np.pi/2)
    assert np.all(cell.physical_bounds[:, 5, 1] < np.pi)
    assert all(rule["parameterized_rqs_coordinates"] == 72 and rule["support_fallback_coordinates"] == 0
               for rule in cell.proof["transport_rules"])
