import json
from pathlib import Path
import sys

import numpy as np
import pytest

from corrective_fusion.config import (effective_hf_config, load_config, load_preset, preflight,
                                      resolve_path, validate_physical_config)
from corrective_fusion.mechanism.config import validate_mechanism_config
from corrective_fusion.mechanism.data import _save_dataset, training_jobs
from corrective_fusion.mechanism.workflow import validate_label_identity


@pytest.mark.parametrize('expression', ['${CF_TEST_DATA_ROOT}', '$CF_TEST_DATA_ROOT', '${CF_TEST_DATA_ROOT}/nested'])
def test_config_root_expansion_finds_existing_data(tmp_path, monkeypatch, expression):
    config_dir = tmp_path / 'configs'
    config_dir.mkdir()
    base = tmp_path / 'shared data'
    destination = base / 'nested' if expression.endswith('/nested') else base
    destination.mkdir(parents=True)
    raw = destination / 'input.npz'
    raw.write_bytes(b'input-location fixture')
    monkeypatch.setenv('CF_TEST_DATA_ROOT', str(base))
    monkeypatch.chdir(tmp_path)
    path = config_dir / 'aspirin.json'
    path.write_text(json.dumps({'preset': 'aspirin', 'root': expression, 'data': {'rmd17': 'input.npz'}}))

    config = load_config(path)

    assert Path(config['project_root']) == destination.resolve()
    assert resolve_path(config, config['data']['rmd17']) == raw.resolve()
    assert preflight(config)['status'] == 'ready'


@pytest.mark.parametrize('root', ['.', '..', '../shared data'])
def test_relative_config_root_stays_relative_to_config_file(tmp_path, monkeypatch, root):
    config_dir = tmp_path / 'configs'
    config_dir.mkdir()
    path = config_dir / 'config.json'
    path.write_text(json.dumps({'root': root}))
    monkeypatch.chdir(tmp_path)
    assert Path(load_config(path)['project_root']) == (config_dir / root).resolve()


def test_config_root_rejects_undefined_environment_variable(tmp_path, monkeypatch):
    monkeypatch.delenv('CF_UNSET_TEST_ROOT', raising=False)
    path = tmp_path / 'config.json'
    path.write_text(json.dumps({'root': '${CF_UNSET_TEST_ROOT}'}))
    with pytest.raises(ValueError, match='缺少运行输入环境变量.*CF_UNSET_TEST_ROOT'):
        load_config(path)


def test_config_root_expands_home_directory(tmp_path):
    path = tmp_path / 'config.json'
    path.write_text(json.dumps({'root': '~/cf-data'}))
    assert Path(load_config(path)['project_root']) == (Path.home() / 'cf-data').resolve()


def test_config_root_rejects_null(tmp_path):
    path = tmp_path / 'config.json'
    path.write_text(json.dumps({'root': None}))
    with pytest.raises(ValueError, match='root.*路径字符串'):
        load_config(path)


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


def test_fab_default_iterations_align_with_50000_replay_updates():
    from corrective_fusion.sampling.training import FABConfig

    assert FABConfig().iterations == 6250
    assert FABConfig().iterations * FABConfig().replay_updates == 50000
    for name in ('physical', 'development'):
        config = load_preset(name)
        assert config['fab']['iterations'] == 6250
        assert config['fab']['iterations'] * config['fab']['replay_updates'] == 50000
        assert config['physical']['reference_hf_prefixes'] == [512, 1024, 1536, 2048]
        validate_physical_config(config)

    for bad_iters in (5000, 6251):
        paper = load_preset('physical')
        paper['fab']['iterations'] = bad_iters
        with pytest.raises(ValueError, match='6250'):
            validate_physical_config(paper)

    paper_bad_prefixes = load_preset('physical')
    paper_bad_prefixes['physical']['reference_hf_prefixes'] = [512]
    with pytest.raises(ValueError, match='reference_hf_prefixes'):
        validate_physical_config(paper_bad_prefixes)

    dev = load_preset('development')
    dev['fab']['iterations'] = 12500
    dev['physical']['reference_hf_prefixes'] = [512, 1024]
    validate_physical_config(dev)


def test_gpu4pyscf_hf_config_validation_and_preflight():
    config = load_preset('physical')
    config['hf'] = {
        'backend': 'gpu4pyscf',
        'python': sys.executable,
        'version': '2.15.1',
        'workers': 8,
        'threads': 1,
        'memory_gib': 8,
        'timeout_seconds': 7200,
        'auxbasis': 'def2-universal-jkfit',
        'tight': False,
    }
    config['molecules'][0]['hf'] = {'workers': 4}
    validate_physical_config(config)
    eff_first = effective_hf_config(config, config['molecules'][0]['id'])
    eff_second = effective_hf_config(config, config['molecules'][1]['id'])
    assert eff_first['backend'] == 'gpu4pyscf' and eff_first['workers'] == 4
    assert eff_second['backend'] == 'gpu4pyscf' and eff_second['workers'] == 8
    report = preflight(config)
    assert any(item['input'] == 'GPU4PySCF Python' for item in report['found'])

    bad = load_preset('physical')
    bad['hf']['backend'] = 'unknown'
    with pytest.raises(ValueError, match='未知 DFT 后端'):
        validate_physical_config(bad)
