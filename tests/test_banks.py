import json
from pathlib import Path

import numpy as np
import pytest

from corrective_fusion.banks import BankManager, certify_streaming_constants
from corrective_fusion.examples import AnalyticSystem
from corrective_fusion.physical.calibration import Candidate
from corrective_fusion.physical.constants import PositiveControls, certify_positive_constants
from corrective_fusion.sampling.flow import BoxSplineFlow, FlowConfig
from corrective_fusion.sampling.rejection import FrozenBase


def base_and_queries():
    system = AnalyticSystem()
    domain = system.domain
    flow = BoxSplineFlow(domain.lower, domain.upper, domain.periodic,
                         FlowConfig(layers=2, bins=4, hidden=8))
    base = FrozenBase(flow, domain)
    queries = []

    def query(y, ids, role, required):
        queries.append((np.asarray(ids).copy(), role, tuple(required)))
        energies = system.sources(y) / system.rt
        return {index: energies[:, index] for index in required}

    return system, base, query, queries


def test_streaming_certificate_matches_array_operator(tmp_path):
    values = np.random.default_rng(96).uniform(0.4, 1.2, (27, 2))
    controls = PositiveControls(np.zeros((2, 2)), np.ones(2), np.array([0.2, 0.3]),
                                0.1, 0.0, 2, np.zeros(2))
    paths = []
    for i, block in enumerate(np.array_split(values, 3)):
        path = tmp_path / f"T-{i}.npy"
        np.save(path, block)
        paths.append(path)
    streamed = certify_streaming_constants(paths, controls, 0.05)
    expected = certify_positive_constants(values, controls.exact_floor / 2,
                                          1 + 2 * controls.exact_floor, delta=0.05,
                                          controls=controls).to_dict()
    for key in ("estimates", "covariance"):
        np.testing.assert_allclose(streamed[key], expected[key], rtol=1e-12, atol=1e-14)
    for actual, reference in zip(streamed["intervals"], expected["intervals"]):
        np.testing.assert_allclose([actual["low"], actual["high"]],
                                    [reference["low"], reference["high"]], rtol=1e-12, atol=1e-14)


def test_partition_role_independence_and_cached_resume(tmp_path):
    system, base, query, queries = base_and_queries()
    settings = dict(looks=[512], dictionary_size=128, chunk_pairs=37, delta=0.05, point_tolerance=100)
    manager = BankManager(base, tmp_path, 765, 1, 0, settings, system.certificates(), query)
    infrastructure = manager.prepare_calibration_bank()
    assert len(infrastructure["dictionary"].center_ids) == 128
    partition = infrastructure["initial_bank"]
    assert partition["dictionary_pair_stop"] <= partition["optimization_pair_slice"][0]
    assert partition["optimization_pair_slice"][1] == partition["certificate_pair_slice"][0]
    assert partition["certificate_pair_slice"][0] < partition["certificate_pair_slice"][1]
    queried_before = np.concatenate([q[0] for q in queries])
    first_cert_id = manager._identity_base("calibration_bank", 0) + 2 * partition["certificate_pair_slice"][0]
    assert np.all(queried_before < first_cert_id)
    np.testing.assert_allclose(infrastructure["base_mass_point"],
                               [(infrastructure["optimization"].region == r).mean() for r in (0, 1)])
    candidates = [Candidate("base", np.empty(0)), Candidate("ss", np.zeros(130)),
                  Candidate("mv", np.zeros(132), variant="mv"),
                  Candidate("equal_energy", np.zeros(130), source=4, variant="equal_energy")]
    probe = next(manager._slices("calibration_bank", 0, *partition["optimization_pair_slice"]))
    sources = manager._source_values("calibration_bank", 0, probe, (0, 1, 2, 3), "optimization")
    blocks, _ = manager._features(candidates, probe, sources)
    for candidate in candidates:
        expected = candidate.features_partial(manager.dictionary, probe["y"].reshape(-1, 6), sources,
                                               probe["log_pre"].ravel(), probe["log_jac"].ravel(), probe["region"].ravel())
        np.testing.assert_allclose(blocks[candidate.name].reshape(expected.shape), expected)
    result = manager.evaluate(candidates, "calibration_bank")
    assert result["point_gate"]
    assert result["method_stops"] == {"ss": 0, "mv": 0}
    assert result["certificates"]["base"]["pair_count"] == 256 - partition["certificate_pair_slice"][0]
    count = len(queries)
    resumed = BankManager(base, tmp_path, 765, 1, 0, settings, system.certificates(), query)
    assert resumed.evaluate(candidates, "calibration_bank") == result
    assert len(queries) == count
    resumed.evaluate([candidates[0]], "validation_bank")
    cal = next((tmp_path / "calibration_bank-0" / "pairs").glob("*.npz"))
    val = next((tmp_path / "validation_bank-0" / "pairs").glob("*.npz"))
    with np.load(cal) as a, np.load(val) as b:
        assert not np.array_equal(a["uniform"], b["uniform"])
        assert not np.intersect1d(a["ids"], b["ids"]).size
    assert all(item["pair_stop"] - item["pair_start"] <= 37 for item in result["counters"]["generation"])


def test_five_looks_keep_controls_and_do_not_claim_total_constant_gate(tmp_path):
    system, base, query, _ = base_and_queries()
    settings = dict(looks=[16, 32, 64, 128, 256], dictionary_size=128,
                    chunk_pairs=19, delta=0.05, point_tolerance=0)
    manager = BankManager(base, tmp_path, 456, 1, 0, settings, system.certificates(), query)
    result = manager.evaluate([Candidate("base", np.empty(0))], "validation_bank",
                              method_requirements={"ss": {"base"}, "mv": {"base"}}, force_all_looks=True)
    assert len(result["looks"]) == 5
    assert result["status"] == "constant_precision_unresolved"
    assert result["five_percent_gate"].startswith("unresolved")
    assert [x["certificate_pairs"] for x in result["looks"]] == [4, 12, 28, 60, 124]
    controls = [x["certificates"]["base"]["controls"] for x in result["looks"]]
    assert all(c == controls[0] for c in controls)
    visits = []

    def stop_after_second(certs, look):
        visits.append(look)
        return look >= 1


    replay = manager.evaluate([Candidate("base", np.empty(0))], "validation_bank",
                              method_requirements={"ss": {"base"}, "mv": {"base"}},
                              stop_callback=stop_after_second, stop_identity={"test_policy": "second_prefix"})
    assert visits == [0, 1]
    assert replay["callback_stopped_at"] == 1 and len(replay["looks"]) == 2
    assert replay["replayed_completed_look_set"]
    visits.clear()
    manager.evaluate([Candidate("base", np.empty(0))], "validation_bank",
                     method_requirements={"ss": {"base"}, "mv": {"base"}},
                     stop_callback=stop_after_second, stop_identity={"test_policy": "second_prefix"})
    assert visits == [0, 1]


def test_missing_interior_proof_is_uncertified_without_fallback(tmp_path):
    _, base, query, queries = base_and_queries()
    manager = BankManager(base, tmp_path, 1, 1, 0, dict(looks=[512], dictionary_size=128), {}, query)
    result = manager.evaluate([Candidate("base", np.empty(0))], "validation_bank")
    assert result["status"] == "uncertified_missing_interior_boxes"
    assert not result["certificates"] and not result["point_gate"]
    assert not queries
    with pytest.raises(ValueError, match="L1"):
        manager.evaluate([Candidate("bad", np.array([3.0]))], "validation_bank")


def test_resume_recovers_atomic_raw_chunk_before_rng_state_commit(tmp_path, monkeypatch):
    import corrective_fusion.banks as bank_module

    system, base, query, _ = base_and_queries()
    settings = dict(looks=[512], dictionary_size=128, chunk_pairs=17)
    manager = BankManager(base, tmp_path / "interrupted", 567, 1, 0, settings, system.certificates(), query)
    original = bank_module.atomic_json
    failed = False

    def interrupt_state(path, value):
        nonlocal failed
        if Path(path).name == "state.json" and not failed:
            failed = True
            raise OSError("模拟原始块落盘后、RNG 状态提交前中断")
        original(path, value)

    monkeypatch.setattr(bank_module, "atomic_json", interrupt_state)
    with pytest.raises(OSError):
        manager._ensure_pairs("validation_bank", 0, 34)
    monkeypatch.setattr(bank_module, "atomic_json", original)
    resumed = BankManager(base, tmp_path / "interrupted", 567, 1, 0, settings, system.certificates(), query)
    uninterrupted = BankManager(base, tmp_path / "continuous", 567, 1, 0, settings, system.certificates(), query)
    resumed._ensure_pairs("validation_bank", 0, 34)
    uninterrupted._ensure_pairs("validation_bank", 0, 34)
    for left, right in zip(resumed._slices("validation_bank", 0, 0, 34),
                           uninterrupted._slices("validation_bank", 0, 0, 34)):
        for field in ("uniform", "y", "region", "ids", "log_pre"):
            np.testing.assert_array_equal(left[field], right[field])


def test_illegal_bank_does_not_query_sources_or_replace_dictionary(tmp_path, monkeypatch):
    system, base, query, queries = base_and_queries()
    monkeypatch.setattr(base.domain, "valid", lambda y: np.zeros(len(y), dtype=bool))
    manager = BankManager(base, tmp_path, 1, 1, 0, dict(looks=[512], dictionary_size=128), system.certificates(), query)
    with pytest.raises(ValueError, match="dictionary_unresolved"):
        manager.prepare_calibration_bank()
    assert not queries
    assert not (tmp_path / "dictionary.json").exists()


def test_source_cache_restores_original_query_price_in_deployment_events(tmp_path):
    system, base, _, _ = base_and_queries()

    class CachedQuery:
        def __init__(self):
            self.calls = 0
            self.last_source_request = {}

        def __call__(self, y, ids, role, required):
            self.calls += 1
            self.last_source_request = {"requested_source_seconds": 2.0, "executed_source_seconds": 0.0}
            return {source: system.sources(y)[:, source] / system.rt for source in required}

    query = CachedQuery()
    manager = BankManager(base, tmp_path, 7, 1, 0, dict(looks=[512], dictionary_size=128), system.certificates(), query)
    manager._ensure_pairs("validation_bank", 0, 8)
    block = next(manager._slices("validation_bank", 0, 0, 8))
    manager._source_values("validation_bank", 0, block, (0,), "certificate")
    event = manager._costs("validation_bank", 0, 8)["source_events"][0]
    np.testing.assert_allclose(event["charged_seconds"] - event["actual_seconds"], 2.0)
    assert event["cache_write_and_binding_seconds"] >= 0
    manager._source_values("validation_bank", 0, block, (0,), "certificate")
    assert query.calls == 1
