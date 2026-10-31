import json
from pathlib import Path

import numpy as np
import pytest

from corrective_fusion.config import load_config, load_preset, validate_physical_config
from corrective_fusion.mechanism.config import validate_mechanism_config
from corrective_fusion.mechanism.data import _save_dataset, training_jobs
from corrective_fusion.mechanism.workflow import validate_label_identity


def test_physical_seed_is_applied_to_independent_components(tmp_path):
    path = tmp_path / 'config.json'
    path.write_text(json.dumps({'preset': 'physical', 'seed': 17, 'flow': {'seed': 19}}))
    config = load_config(path)
    validate_physical_config(config)
    assert config['seed'] == config['fab']['seed'] == 17
    assert config['flow']['seed'] == 19
    assert config['physical']['rbf_centers'] == 128
    assert 'authority' not in config


def test_mechanism_seed_changes_paired_streams_without_changing_job_design(tmp_path):
    path = tmp_path / 'config.json'
    path.write_text(json.dumps({'preset': 'aspirin', 'seed': 17}))
    config = load_config(path)
    validate_mechanism_config(config)
    assert config['root_seed'] == 17 and 'seed' not in config
    jobs = training_jobs('aspirin', root_seed=config['root_seed'])
    assert jobs == training_jobs('aspirin', root_seed=17)
    assert jobs != training_jobs('aspirin', root_seed=0)
    assert len(jobs) == 160
    paired = [row for row in jobs if row['role'] == 'fit' and row['replica'] == 3]
    assert len({(row['init_seed'], row['data_seed']) for row in paired}) == 1


def test_data_seed_is_bound_to_confirmation_labels(tmp_path):
    coords = np.zeros((10, 2, 3))
    coords[:, 1, 0] = np.arange(10) / 10 + 1
    splits = {'train': np.arange(4), 'valid': np.array([4]), 'main': np.arange(5, 9), 'outer': np.array([9])}
    manifest = _save_dataset(tmp_path / 'data', 'aspirin', np.array([6, 1]), coords,
        np.arange(10, dtype=float), np.ones((10, 2, 3)), splits, np.array([0, 2]), {}, seed=17)
    assert manifest['split_seed'] == 17
    with np.load(tmp_path / 'data/calibration.npz') as labels:
        assert int(labels['calibration_seed']) == 17
        bundle = {'molecule': 'aspirin', 'training_energy_origin_ev': manifest['training_energy_origin_ev'],
                  'main_frame_ids': labels['main_frame_ids'], 'split_seed': 17}
        validate_label_identity(labels, bundle, calibration=True)
        bundle['split_seed'] = 0
        with pytest.raises(ValueError, match='种子'):
            validate_label_identity(labels, bundle, calibration=True)


def test_example_preset_does_not_need_repository_configuration_files(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    config = load_preset('example')
    validate_physical_config(config)
    assert config['project_root'] == str(tmp_path)
    assert config['config_file'] == 'preset:example'
    with pytest.raises(ValueError):
        load_preset('../physical')


def test_default_seed_is_shared_by_configs_and_runtime_defaults():
    import inspect
    from corrective_fusion.backends.prepare import prepare_conformers
    from corrective_fusion.mechanism.data import ROOT_SEED
    from corrective_fusion.sampling.flow import FlowConfig
    from corrective_fusion.sampling.training import FABConfig

    root = Path(__file__).resolve().parents[1]
    for name in ('physical', 'development', 'example', 'ethanol', 'aspirin', '3bpa'):
        for config in (load_preset(name), load_config(root / 'configs' / (name + '.json'))):
            assert config.get('root_seed', config.get('seed')) == 1024
            if 'flow' in config:
                assert config['flow']['seed'] == config['fab']['seed'] == 1024
    assert ROOT_SEED == FlowConfig().seed == FABConfig().seed == 1024
    assert inspect.signature(prepare_conformers).parameters['seed'].default == 1024
    assert training_jobs('aspirin') == training_jobs('aspirin', root_seed=1024)
