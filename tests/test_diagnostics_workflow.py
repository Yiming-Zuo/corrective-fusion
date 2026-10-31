import numpy as np
import pytest

from corrective_fusion.physical.calibration import CalibrationData, Candidate, SearchGrid, fit_candidates
from corrective_fusion.physical.dictionary import Dictionary


def _inputs():
    rng = np.random.default_rng(55)
    U = rng.uniform(-1, 1, (160, 2))
    sources = lambda y: np.column_stack((y[:, 0], y[:, 1], y[:, 0]+y[:, 1], y[:, 0]-y[:, 1]))
    dictionary = Dictionary.fit(U, sources(U), np.zeros(len(U)), np.zeros(len(U)), [[-1, 1], [-1, 1]], [False, False])
    y = np.r_[np.tile([-.3, .2], (8, 1)), np.tile([.3, .2], (8, 1))]
    data = CalibrationData(y, (y[:, 0] > 0).astype(int), -y[:, 1]**2, np.zeros(16), np.zeros(16), sources(y), np.arange(16), "calibration")
    bank = CalibrationData(y, data.region, data.log_f, data.log_pre, data.log_jac, data.source_u, np.arange(16)+1000, "optimization_bank")
    return dictionary, data, bank


def test_auxiliary_energy_and_equal_source_fit_use_real_solver(tmp_path):
    dictionary, data, bank = _inputs()

    energy_grid = SearchGrid(sources=(0,), beta_indices=(1,), bandwidth_indices=(1,), penalties=(.1,), quota_numerators=(4,))
    energy, audit = fit_candidates(data, dictionary, bank, [.5, .5], variants=("energy",), grid=energy_grid,
                                   energy_measure="hf_target", checkpoint_path=tmp_path/"energy")
    assert energy["energy"].status == "ok" and audit["attempted_fits"] == 5
    equal_grid = SearchGrid(sources=(4,), beta_indices=(1,), bandwidth_indices=(1,), penalties=(.1,), quota_numerators=(4,))
    equal, audit = fit_candidates(data, dictionary, bank, [.5, .5], variants=("equal_energy",), grid=equal_grid,
                                  checkpoint_path=tmp_path/"equal")
    assert equal["equal_energy"].source == 4 and equal["equal_energy"].required_sources() == (0, 1, 2, 3)
    full = equal["equal_energy"].features(dictionary, data)
    partial = equal["equal_energy"].features_partial(dictionary, data.y, {j: data.source_u[:, j] for j in range(4)}, data.log_pre, data.log_jac, data.region)
    np.testing.assert_allclose(full, partial)
    with pytest.raises(ValueError, match="hf_target"):
        fit_candidates(data, dictionary, bank, [.5, .5], variants=("energy",), grid=energy_grid)


def test_diagnostics_role_guard_prevents_validation_refit():
    from corrective_fusion.diagnostics_workflow import run_diagnostics
    dictionary, data, bank = _inputs()
    data.role = "validation"
    with pytest.raises(ValueError, match="同一 C"):
        run_diagnostics(data, dictionary, bank, [.5, .5], {}, None, None, "unused", {}, 1, 1, 1, None)


def test_failed_grid_items_remain_unresolved_without_weight_clipping(tmp_path):
    dictionary, data, bank = _inputs()
    data.log_f = data.log_f.copy()
    data.log_f[0] = -10000
    grid = SearchGrid(sources=(0,), beta_indices=(1,), bandwidth_indices=(1,), penalties=(.1,), quota_numerators=(4,))
    candidates, audit = fit_candidates(data, dictionary, bank, [.5, .5], variants=("ss", "mv"), grid=grid,
                                       checkpoint_path=tmp_path/"failed")
    assert candidates["ss"].status == "undecided_all_grid_items_failed"
    assert candidates["mv"].status == "undecided_all_grid_items_failed"
    assert len(audit["failures"]) == 6
    assert candidates["mv"].alpha.shape == (132,)
    replay, resumed = fit_candidates(data, dictionary, bank, [.5, .5], variants=("ss", "mv"), grid=grid,
                                      checkpoint_path=tmp_path/"failed")
    assert resumed["executed_fits"] == 0 and replay["mv"].status == candidates["mv"].status
