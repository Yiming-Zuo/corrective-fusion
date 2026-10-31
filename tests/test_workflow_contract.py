from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from corrective_fusion.config import load_config, preflight, validate_physical_config
from corrective_fusion.runtime import RunError, RunStore

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("filename", ["physical.json", "development.json", "example.json"])
def test_supplied_physical_configs_satisfy_current_contract(filename):
    validate_physical_config(load_config(ROOT/"configs"/filename))


def test_fixture_preflight_does_not_require_unused_external_dft(tmp_path):
    config = load_config(ROOT/"configs"/"example.json")
    assert preflight(config)["status"] == "ready"
    config["physical"]["regional_law_certificate"] = str(tmp_path/"missing.json")
    config["physical"]["interval_branch"] = "regional_law"
    result = preflight(config)
    assert result["status"] == "inputs_missing"
    assert result["missing"][0]["input"] == "regional_law_certificate"


def test_paper_allows_declared_importance_fallback():
    config = load_config(ROOT/"configs"/"physical.json")
    config["physical"]["reference_mode"] = "importance"
    validate_physical_config(config)
    result = preflight(config)
    assert not any(item["input"] == "xTB executable" for item in result["missing"])


@pytest.mark.parametrize("path,value", [
    (("physical", "minimum_gain"), .20),
    (("physical", "source_order"), ["off24_medium", "off23_medium", "aimnet2_mean", "off23_large"]),
    (("physical", "precision", "population_mse"), .01),
    (("physical", "inference", "display_hf_delta"), .10),
    (("physical", "inference", "final_delta"), .05),
    (("physical", "constant_point_tolerance"), .1),
    (("physical", "reference_mode"), "silently_ignored_mode"),
    (("physical", "energy_measure"), "uniform_query"),
    (("physical", "ablation_variants"), ["energy"]),
    (("flow", "layers"), 2),
    (("fab", "intermediate_distributions"), 1),
    (("fab", "warmup"), 0),
    (("temperature_kelvin",), 310),
    (("rt_kcal_mol",), .6),
    (("mode",), "papre"),
])
def test_fixed_scientific_config_changes_cannot_be_silently_ignored(path, value):
    config = load_config(ROOT/"configs"/"physical.json")
    current = config
    for name in path[:-1]:
        current = current[name]
    current[path[-1]] = value
    with pytest.raises(ValueError):
        validate_physical_config(config)


def test_resume_binds_flow_parameters_not_only_architecture(tmp_path, monkeypatch):
    import corrective_fusion.physical_workflow as module
    monkeypatch.setattr(module, "FrozenBase", lambda flow, domain: SimpleNamespace(domain=domain))
    config = load_config(ROOT/"configs"/"example.json")
    domain = SimpleNamespace(record={"domain": "fixed_test_domain"})
    class Flow:
        def __init__(self, identity):
            self.identity = identity
        def specification(self):
            return {"same_architecture": True}
        def artifact_identity(self):
            return {"weights": self.identity}
    first = module.PhysicalWorkflow(config, tmp_path/"run", "analytic", domain, Flow("A"), [], None, None)
    first.close()
    second = None
    try:
        with pytest.raises(RunError, match="配置与已冻结运行不同"):
            second = module.PhysicalWorkflow(config, tmp_path/"run", "analytic", domain, Flow("B"), [], None, None, resume=True)
    finally:
        if second is not None:
            second.close()


def test_resume_binds_certificate_contents(tmp_path, monkeypatch):
    import corrective_fusion.physical_workflow as module
    monkeypatch.setattr(module, "FrozenBase", lambda flow, domain: SimpleNamespace(domain=domain))
    config = load_config(ROOT/"configs"/"example.json")
    certificate = tmp_path/"range.json"
    certificate.write_text(json.dumps({"analytic": {"certificate_id": "A"}}))
    config["physical"]["range_certificate"] = str(certificate)
    domain = SimpleNamespace(record={"domain": "fixed_test_domain"})
    flow = SimpleNamespace(specification=lambda: {}, artifact_identity=lambda: {"weights": "fixed"})
    first = module.PhysicalWorkflow(config, tmp_path/"run", "analytic", domain, flow, [], None, None)
    first.close()
    certificate.write_text(json.dumps({"analytic": {"certificate_id": "B"}}))
    second = None
    try:
        with pytest.raises(RunError, match="配置与已冻结运行不同"):
            second = module.PhysicalWorkflow(config, tmp_path/"run", "analytic", domain, flow, [], None, None, resume=True)
    finally:
        if second is not None:
            second.close()


def test_query_initialization_failure_releases_run_lock(tmp_path, monkeypatch):
    import corrective_fusion.physical_workflow as module
    monkeypatch.setattr(module, "FrozenBase", lambda flow, domain: SimpleNamespace(domain=domain))
    def failing_query(*args, **kwargs):
        raise RuntimeError("intentional_source_identity_failure")
    monkeypatch.setattr(module, "QueryRunner", failing_query)
    config = load_config(ROOT/"configs"/"example.json")
    domain = SimpleNamespace(record={"domain": "fixed_test_domain"})
    flow = SimpleNamespace(artifact_identity=lambda: {"weights": "fixed"})
    with pytest.raises(RuntimeError, match="intentional_source_identity_failure") as captured:
        module.PhysicalWorkflow(config, tmp_path/"run", "analytic", domain, flow, [], None, None)

    assert captured.traceback
    frozen = json.loads((tmp_path/"run"/"run.json").read_text())["config"]
    with RunStore(tmp_path/"run", frozen):
        pass
