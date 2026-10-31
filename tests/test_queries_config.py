import json
from pathlib import Path

import numpy as np
import pytest

from corrective_fusion.config import load_config, preflight, validate_physical_config
from corrective_fusion.examples import AnalyticSystem
from corrective_fusion.queries import QueryRunner
from corrective_fusion.runtime import CostLedger


def test_geometry_cache_preserves_outputs_and_charges_each_request(tmp_path):
    system = AnalyticSystem()
    ledger = CostLedger(tmp_path / "events.sqlite")
    queries = QueryRunner(system.domain, system.source_adapters, system.hf,
                          system.source_adapters[3], tmp_path / "queries", ledger, rt=system.rt)
    y = np.tile(system.domain.reference_y, (3, 1))
    y[:, -1] = [-1, 0.2, 2]
    first = queries.source_query(y, role="ss", required=(0, 1, 2, 3))
    assert queries.last_source_request["executed_source_seconds"] > 0
    second = queries.source_query(y, role="mv", required=(0, 1, 2))
    assert queries.last_source_request["executed_source_seconds"] == 0
    assert queries.last_source_request["requested_source_seconds"] > 0
    for key, value in second.items():
        np.testing.assert_array_equal(first[key], value)
    values, log_f, report = queries.hf_values(y, role="calibration", establish_anchor=True)
    cached, cached_f, reused = queries.hf_values(y, role="production")
    np.testing.assert_array_equal(values, cached)
    np.testing.assert_array_equal(log_f, cached_f)
    assert report["executed_calls"] == 3 and reused["executed_calls"] == 0
    assert all(row["per_query_time_status"] == "measured_individually" for row in report["queries"])
    ledger.close()


def test_missing_formal_assets_are_explicit_and_config_preserves_paper():
    config = load_config(Path(__file__).parents[1] / "configs" / "physical.json")
    validate_physical_config(config)
    result = preflight(config)
    assert result["status"] in {"inputs_missing", "ready"}
    assert config["physical"]["reference_hf"] == 512
    assert config["physical"]["n_star_menu"][-1] == 4096
    assert config["physical"]["cost_test_points"][-1] == 2048
    config["physical"]["rbf_centers"] = 11
    with pytest.raises(ValueError, match="128"):
        validate_physical_config(config)


def test_frozen_molecule_identity_cannot_be_relabelled():
    from types import SimpleNamespace
    from corrective_fusion.backends.prepare import MOLECULES, validate_frozen_identity
    _, key, rotor = MOLECULES["F1"]
    domain = SimpleNamespace(record={"molecule": "F1", "inchikey": key, "main_torsion_indices": rotor,
                                     "status": "frozen", "HF_permitted": True})
    validate_frozen_identity("F1", domain)
    with pytest.raises(ValueError, match="身份"):
        validate_frozen_identity("F2", domain)
    domain.record["HF_permitted"] = False
    with pytest.raises(ValueError, match="冻结"):
        validate_frozen_identity("F1", domain)


def test_empty_eligible_rejection_chunk_does_not_query_sources():
    from types import SimpleNamespace
    from corrective_fusion.queries import CandidateFeatures
    features = CandidateFeatures(SimpleNamespace(alpha=np.zeros(132)), None, None, None, "production")
    assert features(np.empty((0, 6))).shape == (0, 132)
    assert features.last_cost["requested_source_seconds"] == 0
