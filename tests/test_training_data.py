import json
import os
from pathlib import Path

import numpy as np
import pytest

from corrective_fusion.mechanism.data import (
    geometric_split_3bpa,
    proportional_block_counts,
    rmd17_splits,
    seed_pair,
    training_jobs,
)
from corrective_fusion.mechanism.training import DEFAULT_TRAINING, stopping_status


def test_formal_seed_groups_and_job_counts():
    aspirin, bpa = training_jobs("aspirin"), training_jobs("3bpa")
    assert len(aspirin) == 160
    assert len(bpa) == 192
    assert len(training_jobs("aspirin", conditional_aspirin=True)) == 192
    streams = []
    for molecule in ("aspirin", "3bpa"):
        for role, count in (("ref", 4), ("fit", 12), ("test", 32)):
            for replica in range(count):
                streams.extend(seed_pair(molecule, role, replica))
    assert len(streams) == len(set(streams))
    paired = [j for j in bpa if j["role"] == "test" and j["replica"] == 7]
    assert {j["width"] for j in paired} == {32, 64, 96, 128}
    assert len({(j["init_seed"], j["data_seed"]) for j in paired}) == 1


def test_time_block_assignment_and_guards():
    assert proportional_block_counts(55) == dict(train=10, valid=3, main=21, outer=21)
    assert proportional_block_counts(21) == dict(train=4, valid=1, main=8, outer=8)
    old = np.arange(210000)
    splits, blocks, calibration = rmd17_splits(old)
    assert {k: len(v) for k, v in splits.items()} == dict(train=950, valid=50, main=8192, outer=8192)
    seen = set()
    for role, rows in splits.items():
        assert all((old[rows] % 10000 >= 1000) & (old[rows] % 10000 < 9000))
        assert not seen.intersection(blocks[role])
        seen.update(blocks[role])
    assert len(set(calibration)) == 256
    again = rmd17_splits(old)
    for role in splits:
        np.testing.assert_array_equal(splits[role], again[0][role])


def test_geometric_pool_uses_fixed_ties_and_all_remaining_frames():

    numbers = [6, 6, 1]
    coords = np.zeros((7, 3, 3))
    coords[:, 1, 0] = [1, 2, 3, 4, 5, 6, 7]
    coords[:, 2, 1] = 1
    main, outer = geometric_split_3bpa(numbers, coords, main_size=3)
    np.testing.assert_array_equal(main, [0, 3, 6])
    np.testing.assert_array_equal(outer, [1, 2, 4, 5])
    tied = np.repeat(coords[0:1], 7, axis=0)
    np.testing.assert_array_equal(geometric_split_3bpa(numbers, tied, 3)[0], [0, 1, 2])
    with pytest.raises(ValueError):
        geometric_split_3bpa(numbers, np.full((7, 3, 3), np.nan), 3)


def test_mature_stopping_requires_minimum_and_three_floor_windows():
    settings = DEFAULT_TRAINING
    assert not stopping_status([1.0] * 499, [1e-6] * 499)
    assert stopping_status([1.0] * 500, [1e-6] * 500)
    assert not stopping_status([1.0] * 500, [1e-5] * 201 + [1e-6] * 299)
    losses = [1.0] * 300 + [0.9] * 100 + [0.8] * 100
    assert not stopping_status(losses, [1e-6] * 500, settings)
    with pytest.raises(ValueError):
        stopping_status([1.0], [])


def test_separate_label_files_bind_molecule_pool_order_origin_and_sampling(tmp_path):
    from corrective_fusion.mechanism.data import _save_dataset

    coords = np.zeros((10, 2, 3))
    coords[:, 1, 0] = np.arange(10) + 1
    energies = np.arange(10, dtype=float)
    splits = dict(train=np.array([0, 1]), valid=np.array([2, 3]), main=np.array([4, 5, 6, 7]), outer=np.array([8, 9]))
    _save_dataset(tmp_path, "ethanol", np.array([6, 1]), coords, energies, np.ones_like(coords),
                  splits, np.array([0, 2]), {"dataset": "test fixture"})
    with np.load(tmp_path / "calibration.npz", allow_pickle=False) as cal:
        assert str(cal["molecule"]) == "ethanol" and str(cal["sampling_design"]) == "srswor"
        assert float(cal["energy_origin_ev"]) == 0.5
        np.testing.assert_array_equal(cal["main_frame_ids"], [4, 5, 6, 7])
        np.testing.assert_array_equal(cal["calibration_frame_ids"], [4, 6])
        np.testing.assert_array_equal(cal["energy_ev"], [3.5, 5.5])
        assert "outer_energy_ev" not in cal
    with np.load(tmp_path / "sealed_labels.npz", allow_pickle=False) as sealed:
        np.testing.assert_array_equal(sealed["outer_frame_ids"], [8, 9])
        np.testing.assert_array_equal(sealed["calibration_positions"], [0, 2])


@pytest.mark.skipif(not os.environ.get("CF_TRAINING_SMOKE_DATA"), reason="需显式提供实际训练输入，避免自动启动训练")
def test_actual_mace_two_epoch_resume_and_prediction(tmp_path):
    import torch
    from corrective_fusion.mechanism.training import assemble_outputs, predict, train

    data_dir = Path(os.environ["CF_TRAINING_SMOKE_DATA"])
    cfg = dict(molecule="ethanol", role="development", replica=0, width=32,
               data_dir=str(data_dir), device="cpu", num_threads=2, smoke=True, epochs=1)
    split_dir, full_dir = tmp_path / "resumed", tmp_path / "continuous"
    working_directory = Path.cwd()
    first = train(cfg, split_dir)
    assert Path.cwd() == working_directory
    assert first["status"] == "smoke_completed" and not first["mature_replica"]
    cfg["epochs"] = 2
    resumed = train(cfg, split_dir, resume=True)
    continuous = train(cfg, full_dir)
    assert resumed["parameter_count"] == continuous["parameter_count"]
    a = torch.load(split_dir / "resume.pt", weights_only=False)
    b = torch.load(full_dir / "resume.pt", weights_only=False)
    assert a["losses"] == b["losses"]
    for name in a["model"]:
        torch.testing.assert_close(a["model"][name], b["model"][name], rtol=0, atol=0)
    assert train(cfg, split_dir, resume=True) == resumed
    assert not (split_dir / "epochs.jsonl").exists()
    assert not (split_dir / "logs").exists() and not (split_dir / "metrics").exists()
    attempts = [json.loads(line) for line in (split_dir / "attempts.jsonl").read_text().splitlines()]
    assert len(attempts) == 2
    assert all(attempt["process_seconds"] > 0 for attempt in attempts)

    (split_dir / "result.json").unlink()
    (split_dir / "progress.json").unlink()
    recovered = train(cfg, split_dir, resume=True)
    assert recovered["epochs"] == 2 and recovered["best_epoch"] == resumed["best_epoch"]
    assert recovered["progress_recovered_from_checkpoint"]
    assert not (split_dir / "epochs.jsonl").exists()
    with pytest.raises(ValueError, match="非收敛"):
        predict(split_dir)
    predict(split_dir, allow_smoke=True)
    record = assemble_outputs([split_dir], data_dir, tmp_path / "dev.npz", "development", allow_smoke=True)
    assert record["shape"][:2] == [1, 1]
    output = np.load(tmp_path / "dev.npz")
    assert not output["mature_replicas"]
    assert np.isfinite(output["main_energies"]).all()
    changed = dict(cfg, num_threads=1)
    with pytest.raises(ValueError, match="恢复"):
        train(changed, split_dir, resume=True)
