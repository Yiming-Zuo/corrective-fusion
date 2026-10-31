from itertools import product

import numpy as np
import torch

from corrective_fusion.examples import AnalyticSystem


def test_full_internal_coordinates_round_trip_and_cartesian_adapters():
    system = AnalyticSystem()
    domain = system.domain
    rng = np.random.default_rng(8103)
    y = rng.uniform(domain.lower, domain.upper, size=(31, domain.dimension))
    assert domain.dimension == 3 * domain.n_atoms - 6
    xyz = domain.to_cartesian(y)
    np.testing.assert_allclose(domain.from_cartesian(xyz), y, rtol=1e-13, atol=2e-14)
    np.testing.assert_allclose(system.hf.evaluate(xyz), system.energy(y), rtol=1e-13, atol=2e-14)
    for index, adapter in enumerate(system.source_adapters):
        np.testing.assert_allclose(adapter.evaluate(xyz), system.sources(y)[:, index], rtol=1e-13, atol=2e-14)
    expected = 2 * np.log(y[:, :3]).sum(axis=1) + np.log(np.sin(y[:, 3:5])).sum(axis=1)
    np.testing.assert_allclose(domain.log_jacobian(y), expected, rtol=0, atol=0)


def test_actual_fab_target_has_physical_jacobian_and_correct_gradient():
    system = AnalyticSystem()
    y = np.tile(system.domain.reference_y, (2, 1))
    y[0, -1], y[1, -1] = 0.7, -2.3
    tensor = torch.tensor(y, dtype=torch.float64, requires_grad=True)
    target = system.torch_log_target(tensor)
    np.testing.assert_allclose(target.detach().numpy(), system.log_target(y), rtol=1e-14, atol=1e-14)
    gradient = torch.autograd.grad(target.sum(), tensor)[0].numpy()
    epsilon = 1e-6
    for coordinate in range(6):
        offset = np.zeros_like(y)
        offset[:, coordinate] = epsilon
        finite_difference = (system.log_target(y + offset) - system.log_target(y - offset)) / (2 * epsilon)
        np.testing.assert_allclose(gradient[:, coordinate], finite_difference, rtol=2e-8, atol=3e-10)
    reconstructed = system.domain.from_cartesian(system.domain.to_cartesian(tensor))
    torch.testing.assert_close(reconstructed, tensor, rtol=1e-12, atol=1e-12)
    y[0, 0] = system.domain.lower[0] / 2
    assert np.isneginf(system.log_target(y)[0])


def test_analytic_certificates_hold_for_boundaries_and_boxes():
    system = AnalyticSystem()
    domain, certificate = system.domain, system.certificates()
    corners = np.array(list(product((0.0, 1.0), repeat=6)))
    y = domain.lower + corners * (domain.upper - domain.lower)
    middle = np.random.default_rng(129).uniform(domain.lower, domain.upper, size=(1000, 6))
    y = np.concatenate((y, middle))
    values = system.log_target(y)
    for region, name in ((0, "C"), (1, "O")):
        lower, upper = certificate["log_f_bounds"][name]
        selected = values[domain.region(y) == region]
        assert np.all(selected >= lower) and np.all(selected <= upper)
    for box in certificate["boxes"]:
        box_corners = np.array(box["lower"]) + corners * (np.array(box["upper"]) - box["lower"])
        assert domain.valid(box_corners).all()
        assert np.all(domain.region(box_corners) == box["region"])
        assert box["volume"] > 0
    assert certificate["proposal_density_bound"] is False


def test_independent_quadrature_reference_and_error_enclosure():
    system = AnalyticSystem()
    reference = system.reference()
    assert 0 < reference["p"] < 1
    assert reference["production_samples_used"] == 0
    assert reference["physical_jacobian_included"] is True
    assert reference["p"] == reference["I_C"] / (reference["I_C"] + reference["I_O"])
    np.testing.assert_allclose(reference["free_energy"], -system.rt * np.log(reference["I_C"] / reference["I_O"]))
    for field in ("p", "free_energy", "I_C", "I_O"):
        low, high = reference["error_bounds"][field]
        assert low <= reference[field] <= high
    assert np.diff(reference["error_bounds"]["p"])[0] < 1e-5
    coarse = system.reference(midpoint_cells=64)
    assert coarse["error_bounds"]["p"][0] < reference["error_bounds"]["p"][0]
    assert coarse["error_bounds"]["p"][1] > reference["error_bounds"]["p"][1]
