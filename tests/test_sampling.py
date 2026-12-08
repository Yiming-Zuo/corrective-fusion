import math

import numpy as np
import pytest
import torch

from corrective_fusion.sampling import (
    BoxSplineFlow, FABConfig, FABTrainer, FlowConfig, FrozenBase,
    ReferenceMixture, ReferenceState,
    SamplerFailed, SamplingExhausted, antithetic_pre_bank, coupled_regional_sample,
    interleave_strata, quota_prefix, regional_sample,
    prefix_sampling_cost,
)


class BoxDomain:
    lower = np.array([-math.pi, 0.0])
    upper = np.array([math.pi, 1.0])
    periodic = np.array([True, False])
    dimension = 2

    def valid(self, y):
        return np.all(np.isfinite(y) & (y >= self.lower) & (y <= self.upper), axis=1)

    def region(self, y):
        return (np.abs(y[:, 0]) >= math.pi / 2).astype(int)


def flow():
    return BoxSplineFlow(BoxDomain.lower, BoxDomain.upper, BoxDomain.periodic,
                         FlowConfig(layers=2, hidden=8, bins=4))


@pytest.fixture(autouse=True)
def single_thread():
    original = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(original)


def test_flow_density_inverse_and_physical_jacobian(tmp_path):
    f = flow()
    u = torch.tensor([[0.21, 0.47], [0.71, 0.11]], dtype=torch.float64)
    y, logq = f.map_uniform(u)
    assert torch.allclose(f.log_prob(y), logq, atol=2e-12)
    z, _ = f.latent_from_uniform(u)
    _, ld = f.to_physical(z)
    jac = torch.autograd.functional.jacobian(lambda zz: f.to_physical(zz[None])[0][0], z[0])
    assert torch.allclose(torch.linalg.slogdet(jac)[1], ld[0], atol=1e-12)
    periodic_ends = torch.tensor([[-math.pi, .4], [math.pi, .4]], dtype=torch.float64)
    assert torch.allclose(f.log_prob(periodic_ends)[0], f.log_prob(periodic_ends)[1], atol=1e-12)
    assert torch.isneginf(f.log_prob(torch.tensor([[0, 0], [0, 1.1]], dtype=torch.float64))).all()

    x, w = np.polynomial.legendre.leggauss(128)
    sample_y = np.c_[np.zeros(len(x)), (x + 1) / 2]
    integral = np.dot(np.exp(f.log_prob(sample_y).detach().numpy()), w / 2) * 2 * math.pi
    assert abs(integral - 1) < 2e-6
    tails = torch.tensor([[.4, -8.0], [-.7, 7.0]], dtype=torch.float64)
    assert torch.allclose(f.latent_log_prob(tails), f.base_log_prob(tails), atol=5e-7)
    f.save(tmp_path / "flow.pt")
    restored = BoxSplineFlow.load(tmp_path / "flow.pt")
    assert torch.equal(restored.log_prob(y), f.log_prob(y))
    assert restored.artifact_identity() == f.artifact_identity()
    identity = restored.artifact_identity()
    with torch.no_grad():
        next(restored.parameters()).add_(.01)
    assert restored.specification() == identity["specification"]
    assert restored.artifact_identity() != identity


def test_pre_mixture_bank_is_before_legality_filter():
    d = BoxDomain()
    d.valid = lambda y: y[:, 1] > .4
    base = FrozenBase(flow(), d)
    rng = np.random.default_rng(71)
    bank = antithetic_pre_bank(base, 256, rng)
    paired_u = np.stack((bank.uniform, 1 - bank.uniform), axis=1)
    assert np.array_equal(bank.y.reshape(-1, 2), base.map_uniform(paired_u.reshape(-1, 3)))
    assert np.any(~bank.valid)
    assert np.all(bank.region[~bank.valid] == -1)
    y = bank.y.reshape(-1, 2)
    expected = np.logaddexp(math.log(.98) + base.flow.log_prob(y).detach().numpy(),
                            math.log(.02) - math.log(2 * math.pi))
    assert np.allclose(base.log_pre(y), expected)


def test_rejection_and_coupling_have_correct_marginals():
    base = FrozenBase(flow(), BoxDomain())
    feature = lambda y: np.cos(y[:, :1])
    rng = np.random.default_rng(44)
    a, b = coupled_regional_sample(base, feature, np.array([.6]), 4000,
                                   feature, np.array([-.7]), 4000, 0, rng, chunk_size=512)
    grid = np.linspace(-math.pi / 2, math.pi / 2, 20001)
    for batch, alpha in ((a, .6), (b, -.7)):
        expected = np.trapz(np.cos(grid) * np.exp(-alpha * np.cos(grid)), grid) / np.trapz(np.exp(-alpha * np.cos(grid)), grid)
        assert abs(np.cos(batch.y[:, 0]).mean() - expected) < .018
        assert np.all(np.abs(batch.y[:, 0]) < math.pi / 2)
        assert batch.counters["accepted"] == 4000
        assert batch.counters["pre_proposals"] >= 4000
        prefix = prefix_sampling_cost(batch, 512)
        assert prefix["last_accepted_id"] == batch.ids[511]
        assert prefix["pre_proposals"] <= batch.counters["pre_proposals"]
        assert 0 <= prefix["sampling_seconds"] <= batch.counters["sampling_seconds"]
        assert batch.counters["wall_seconds"] == batch.counters["sampling_seconds"] + batch.counters["feature_charged_seconds"]

    assert a.counters["proposal_trace"][0]["base_map_seconds"] == b.counters["proposal_trace"][0]["base_map_seconds"]
    common = np.intersect1d(a.ids, b.ids)
    assert 0 < len(common) < 4000
    aa, bb = coupled_regional_sample(base, feature, np.array([.6]), 64,
                                     feature, np.array([.6]), 64, 1, rng)
    assert np.array_equal(aa.ids, bb.ids)
    assert np.array_equal(aa.y, bb.y)


def test_quota_prefix_and_failure_preserve_accounting():
    for k in range(1, 8):
        region = quota_prefix(4096, k)
        for n in (128, 192, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096):
            assert np.sum(region[:n] == 0) == n * k // 8
        ordered = interleave_strata(np.zeros((512 * k, 2)), np.ones((512 * (8 - k), 2)), k)
        assert np.array_equal(ordered[:, 0], region)
    d = BoxDomain()
    d.valid = lambda y: np.zeros(len(y), bool)
    with pytest.raises(SamplingExhausted) as exc:
        regional_sample(FrozenBase(flow(), d), lambda y: y[:, :1], [0], 0, 8,
                         np.random.default_rng(2), max_proposals=16, chunk_size=8)
    assert exc.value.partial.counters["pre_proposals"] == 16
    assert len(exc.value.partial.y) == 0
    with pytest.raises(ValueError, match="L1"):
        regional_sample(FrozenBase(flow(), BoxDomain()), lambda y: y[:, :1], [3], 0, 8,
                         np.random.default_rng(2))


def test_real_fab_updates_and_exact_resume(tmp_path):
    def log_target(y):
        return 1.7 * torch.cos(y[:, 0]) - 12 * (y[:, 1] - .7).square()

    cfg = FABConfig(batch_size=8, iterations=3, warmup=1, intermediate_distributions=2,
                    leapfrog_steps=2, replay_updates=2, buffer_min_batches=2, buffer_max_batches=4)
    uninterrupted = FABTrainer(flow(), log_target, cfg)
    initial = {k: v.clone() for k, v in uninterrupted.flow.state_dict().items()}
    first = uninterrupted.step()
    assert first["counters"]["ais_batches"] == 3
    assert first["counters"]["replay_updates"] == 2
    assert first["counters"]["target_evaluations"] > 0
    uninterrupted.checkpoint(tmp_path / "checkpoint.pt")
    second = uninterrupted.step()
    resumed = FABTrainer(flow(), log_target, cfg).resume(tmp_path / "checkpoint.pt")
    second_resumed = resumed.step()
    assert second["loss"] == second_resumed["loss"]
    assert any(not torch.equal(initial[k], v) for k, v in uninterrupted.flow.state_dict().items())
    for k, v in uninterrupted.flow.state_dict().items():
        assert torch.equal(v, resumed.flow.state_dict()[k])
    assert torch.equal(uninterrupted.buffer.log_weight, resumed.buffer.log_weight)
    assert torch.equal(uninterrupted.generator.get_state(), resumed.generator.get_state())


def test_fab_invalid_target_is_a_failure(tmp_path):
    trainer = FABTrainer(flow(), lambda y: torch.full((len(y),), float("nan"), dtype=y.dtype),
                          FABConfig(batch_size=4, iterations=1, intermediate_distributions=1,
                                    leapfrog_steps=1, replay_updates=1, buffer_min_batches=1,
                                    buffer_max_batches=2))
    with pytest.raises(FloatingPointError):
        trainer.train(tmp_path / "failed.pt")
    record = torch.load(tmp_path / "failed.pt", weights_only=False)
    assert record["status"] == "failed"
    assert record["iteration"] == 0
    assert record["counters"]["failed_steps"] == 1
    assert record["counters"]["wall_seconds"] > 0


def test_defensive_reference_density_and_joint_mass_propagation():
    base = FrozenBase(flow(), BoxDomain())
    state = ReferenceState(lambda y: np.empty((len(y), 0)), np.empty(0), 4,
                           np.log([.5, .5]), "base-with-equal-quota")
    reference = ReferenceMixture(base, [state], base_mass={"estimate": 1.0, "bounds": [.98, 1]})
    sample = reference.sample(500, np.random.default_rng(32), chunk_size=128)
    assert len(np.unique(sample.ids)) == 500
    assert len(sample.y) == 500
    assert all("wide_proposals" not in row for row in sample.counters["components"])
    assert np.allclose(reference.log_prob(sample.y), base.log_pre(sample.y))
    low, high = reference.log_prob_interval(sample.y)
    assert np.all(low <= reference.log_prob(sample.y))
    assert np.all(high >= reference.log_prob(sample.y))
    changed = reference.log_prob_joint(sample.y, base_mass=.98, state_masses=[[.5, .5]])
    assert np.all(changed >= reference.log_prob(sample.y))
    assert sample.counters["pre_proposals"] >= 500

    tilted = ReferenceState(lambda y: np.cos(y[:, :1]), np.array([.4]), 3,
                            np.log([.45, .55]), "tilted-state")
    mixed = ReferenceMixture(base, [tilted], base_mass={"estimate": .95, "bounds": [.9, 1.0]})
    sample_t = mixed.sample(200, np.random.default_rng(33), chunk_size=128)
    expected_t = np.logaddexp.reduce(np.stack([
        math.log(.75) + base.log_pre(sample_t.y) - math.log(.95),
        math.log(.25 * (3 / 8)) + base.log_regional(sample_t.y, tilted.features_fn, tilted.alpha, 0, math.log(.45)),
        math.log(.25 * (5 / 8)) + base.log_regional(sample_t.y, tilted.features_fn, tilted.alpha, 1, math.log(.55)),
    ]), axis=0)
    assert np.allclose(mixed.log_prob(sample_t.y), expected_t)
    t_low, t_high = mixed.log_prob_interval(sample_t.y)
    assert np.all(t_low <= mixed.log_prob(sample_t.y)) and np.all(t_high >= mixed.log_prob(sample_t.y))


def test_cached_source_requests_are_charged_to_each_deployment():
    class CachedFeature:
        def __call__(self, y):
            self.last_cost = {"requested_source_seconds": .25 * len(y), "executed_source_seconds": 0.}
            return np.cos(y[:, :1])
    base = FrozenBase(flow(), BoxDomain())
    a, b = coupled_regional_sample(base, CachedFeature(), [0.1], 16,
                                   CachedFeature(), [0.2], 16, 0, np.random.default_rng(5), chunk_size=32)
    for batch in (a, b):
        cost = prefix_sampling_cost(batch, 8)
        assert cost["requested_source_seconds"] > 0
        assert cost["executed_source_seconds"] == 0
        assert cost["feature_seconds"] >= cost["requested_source_seconds"]
        assert cost["feature_seconds"] > cost["feature_actual_seconds"]


class _ClosedBase:
    dimension = 2

    def __init__(self):
        self.domain = self

    def sample_pre(self, n, rng):
        return rng.random((n, 2))

    def valid(self, y):
        return np.ones(len(y), bool)

    def region(self, y):
        return np.zeros(len(y), int)


def test_exact_rejection_none_cap_and_zero_requested_side():
    base = _ClosedBase()

    def unused(y):
        pytest.fail("零目标方不应查询特征")

    a, b = coupled_regional_sample(base, unused, [0.], 0, unused, [], 40, 0,
                                   np.random.default_rng(771), max_proposals=None, chunk_size=16)
    assert a.status == "not_requested" and a.requested == 0
    assert a.y.shape == (0, 2) and a.counters["wall_seconds"] == 0
    assert a.counters["proposal_trace"] == []
    assert b.status == "complete" and len(b.y) == 40
    assert b.counters["exact_rejection_without_cap"]
    with pytest.raises(ValueError, match="至少一方"):
        coupled_regional_sample(base, unused, [], 0, unused, [], 0, 0, np.random.default_rng(1))


@pytest.mark.parametrize("failure_mode", ["raise", "nan"])
def test_one_feature_failure_preserves_other_method_and_completed_short_prefix(failure_mode):
    class FailsSecondBatch:
        calls = 0
        def __call__(self, y):
            self.calls += 1
            if self.calls == 2:
                if failure_mode == "raise":
                    raise FloatingPointError("injected source failure")
                return np.full((len(y), 1), np.nan)
            return np.zeros((len(y), 1))

    base, failed_feature = _ClosedBase(), FailsSecondBatch()
    with pytest.raises(SamplerFailed) as error:
        coupled_regional_sample(base, failed_feature, [0.], 64, None, [], 48, 0,
                                np.random.default_rng(55), max_proposals=None, chunk_size=16)
    a, b = error.value.partial
    assert a.status == "failed" and a.failure["kind"] == "feature_error"
    assert a.failure["features_imputed"] is False
    assert a.failure["y"].shape == (16, 2)
    assert len(a.y) == 16 and len(b.y) == 48 and b.status == "complete"
    assert failed_feature.calls == 2
    short_cost = prefix_sampling_cost(a, 8)
    assert short_cost["pre_proposals"] == 16
    assert short_cost["wall_seconds"] < a.counters["wall_seconds"]
    assert a.counters["failed_feature_points"] == 16
    healthy = regional_sample(base, None, [], 0, 48, np.random.default_rng(55), max_proposals=None, chunk_size=16)
    assert np.array_equal(b.y, healthy.y) and np.array_equal(b.ids, healthy.ids)


def test_explicit_cap_retains_complete_partner_and_partial_longer_method():
    with pytest.raises(SamplingExhausted) as error:
        coupled_regional_sample(_ClosedBase(), None, [], 8, None, [], 32, 0,
                                np.random.default_rng(3), max_proposals=16, chunk_size=8)
    a, b = error.value.partial
    assert a.status == "complete" and len(a.y) == 8
    assert b.status == "exhausted" and len(b.y) == 16
    assert b.failure["kind"] == "proposal_cap" and b.failure["limit"] == 16
    assert prefix_sampling_cost(b, 8)["pre_proposals"] == 8


def test_shared_numerical_sampler_failure_has_no_fake_accepted_points():
    class InvalidBase(_ClosedBase):
        calls = 0
        def sample_pre(self, n, rng):
            self.calls += 1
            return super().sample_pre(n, rng) if self.calls == 1 else np.full((n, 2), np.nan)

    with pytest.raises(SamplerFailed) as error:
        coupled_regional_sample(InvalidBase(), None, [], 8, None, [], 32, 0,
                                np.random.default_rng(4), max_proposals=None, chunk_size=8)
    a, b = error.value.partial
    assert a.status == "complete" and len(a.y) == 8
    assert b.status == "failed" and b.failure["kind"] == "shared_sampler_error"
    assert len(b.y) == 8 and np.isfinite(b.y).all()
    assert b.counters["proposal_trace"][-1]["accepted_ids"] == []


def test_fab_ais_deduplicates_to_exact_33_target_calls_with_identical_weights():
    def log_target(y):
        return 1.7 * torch.cos(y[:, 0]) - 12.0 * (y[:, 1] - 0.7).square()

    cfg = FABConfig(batch_size=8, iterations=2, warmup=1, intermediate_distributions=8,
                    leapfrog_steps=4, replay_updates=2, buffer_min_batches=2, buffer_max_batches=4, seed=1024)
    f_dedup = flow()
    f_ref = flow()
    trainer = FABTrainer(f_dedup, log_target, cfg)
    z_new, lw_new, lq_new, info_new = trainer.ais()
    assert trainer.counters["target_evaluations"] == 8 * (1 + 8 * 4)

    gen = torch.Generator().manual_seed(1024)
    u = torch.rand((8, 2), dtype=torch.float64, generator=gen).clamp(
        torch.finfo(torch.float64).eps / 2, 1 - torch.finfo(torch.float64).eps / 2
    )
    with torch.no_grad():
        z, lq = f_ref.latent_from_uniform(u)
        y, bd = f_ref.to_physical(z)
        lp = log_target(y) + bd
    betas = np.linspace(0.0, 1.0, 10)
    lw = 2.0 * betas[1] * (lp - lq)
    eps = torch.full((8,), cfg.step_size, dtype=torch.float64)
    accs = []
    for j in range(8):
        beta = float(betas[j + 1])

        def vg(zz):
            zz = zz.detach().requires_grad_(True)
            q = f_ref.latent_log_prob(zz)
            yy, bld = f_ref.to_physical(zz)
            p = log_target(yy) + bld
            v = (1.0 - 2.0 * beta) * q + 2.0 * beta * p
            g = torch.autograd.grad(v.sum(), zz)[0].clamp(-cfg.gradient_clip, cfg.gradient_clip)
            return v.detach(), g.detach()

        v0, g = vg(z)
        m0 = torch.randn(z.shape, dtype=torch.float64, generator=gen)
        m, pos = m0.clone(), z.clone()
        for _ in range(4):
            m = m + 0.5 * eps[j] * g
            pos = f_ref.wrap(pos + eps[j] * m).detach()
            v, g = vg(pos)
            m = m + 0.5 * eps[j] * g
        la = v - v0 + 0.5 * (m0.square().sum(-1) - m.square().sum(-1))
        acc = torch.exp(torch.minimum(la, torch.zeros_like(la)))
        uu = torch.rand(len(z), dtype=torch.float64, generator=gen)
        z = torch.where((uu < acc)[:, None], pos, z)
        accs.append(float(acc.mean()))
        with torch.no_grad():
            lq = f_ref.latent_log_prob(z)
            yy, bld = f_ref.to_physical(z)
            lp = log_target(yy) + bld
            lw = lw + 2.0 * (betas[j + 2] - betas[j + 1]) * (lp - lq)

    assert torch.allclose(z_new, z, atol=1e-12)
    assert torch.allclose(lw_new, lw, atol=1e-12)
    assert torch.allclose(lq_new, lq, atol=1e-12)
    assert max(abs(a - b) for a, b in zip(info_new["hmc_acceptance"], accs)) < 1e-12


def test_dual_region_warmstart_preserves_domain_and_populates_both_regions():
    import inspect
    from corrective_fusion.backends.coordinates import MolecularDomain, build_zmatrix
    from corrective_fusion.sampling import warmstart_flow_on_domain

    sig = inspect.signature(warmstart_flow_on_domain)
    assert sig.parameters["target_legal_rate"].default == 0.50
    assert sig.parameters["min_region_rate"].default == 0.10

    xyz = np.array([[-.3, .92, 0.], [0., 0., 0.], [1.45, 0., 0.], [1.75, -.5, .77]])
    bonds = [[0, 1, 1], [1, 2, 1], [2, 3, 1]]
    bases, zmat = build_zmatrix([1, 8, 8, 1], bonds, xyz)
    domain = MolecularDomain({
        "symbols": ["H", "O", "O", "H"], "atomic_numbers": [1, 8, 8, 1],
        "atom_maps": [1, 2, 3, 4], "reference_angstrom": xyz.tolist(), "bonds": bonds,
        "base_atoms": bases, "z_matrix": zmat, "covalent_radii_angstrom": [.31, .66, .66, .31],
        "main_torsion_indices": [0, 1, 2, 3], "carbon_stereocenters": [],
    })
    y_c = domain.reference_y.copy()
    y_o = domain.reference_y.copy()
    y_c[domain.dihedral_indices[0]] = 0.6
    y_o[domain.dihedral_indices[0]] = 2.5
    xyz_c = domain.to_cartesian(y_c[None])[0]
    xyz_o = domain.to_cartesian(y_o[None])[0]
    assert domain.valid(np.stack([y_c, y_o])).all()
    assert set(domain.region(np.stack([y_c, y_o])).tolist()) == {0, 1}

    lower0, upper0, periodic0, vol0 = domain.lower.copy(), domain.upper.copy(), domain.periodic.copy(), domain.box_volume
    fl = BoxSplineFlow(domain.lower, domain.upper, domain.periodic, FlowConfig(layers=2, hidden=16, bins=4, seed=1024))
    ws = warmstart_flow_on_domain(fl, domain, seed_conformers_xyz=[xyz_c, xyz_o],
                                  steps=60, batch_size=64, probe_samples=256)
    assert np.array_equal(domain.lower, lower0) and np.array_equal(domain.upper, upper0)
    assert np.array_equal(domain.periodic, periodic0) and domain.box_volume == vol0
    assert ws["status"] == "completed"
    assert ws["post_legal_fraction"] >= 0.5
    assert ws["post_region_counts"][0] > 0 and ws["post_region_counts"][1] > 0
    assert len(ws["post_region_fractions"]) == 2
    assert min(ws["post_region_fractions"]) >= 0.10
    assert ws["meets_gate"] is True
