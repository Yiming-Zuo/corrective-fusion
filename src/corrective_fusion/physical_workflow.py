from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from .config import effective_hf_config, resolve_path, validate_physical_config
from .molecules import molecule_id, molecule_label
from .queries import CandidateFeatures, QueryRunner
from .runtime import RunError, RunStore, atomic_json, atomic_npz, random_stream
from .physical.calibration import CalibrationData, Candidate, fit_candidates
from .physical.dictionary import Dictionary
from .physical.estimation import (deployment_interval, plan_sample_size, stratified_estimate,
                                 IndependentUniformLogLaw, regional_law_deployment_interval, REGIONAL_AMPLITUDES)
from .physical.inference import WeightRangeCertificate, build_validation_set, nested_adoption
from .physical.statistics import Interval
from .sampling import FrozenBase
from .sampling.rejection import (regional_sample, coupled_regional_sample, prefix_sampling_cost,
                                 SampleBatch, SamplingExhausted, SamplerFailed)

PRODUCTION_RNG_SCHEME = "independent_region_streams_v1"


def save_data(path, data, **extra):
    atomic_npz(path, **{k: np.asarray(v) for k, v in vars(data).items()}, **extra)


def load_data(path):
    with np.load(path, allow_pickle=False) as values:
        fields = {key: values[key] for key in CalibrationData.__dataclass_fields__ if key != "role"}
        fields["role"] = str(values["role"].item())
        return CalibrationData(**fields)


def mass_intervals(certificate):
    return tuple(Interval(float(row["low"]), float(row["high"]), row.get("status", "ok"))
                 for row in certificate["intervals"])


def planning_outcome(candidate, operation):

    if candidate.status != "ok":
        return {"n_star": None, "status": "candidate_unavailable", "candidate_status": candidate.status}
    try:
        return operation()
    except (ValueError, FloatingPointError, OverflowError, KeyError) as error:
        return {"n_star": None, "status": "planning_unresolved", "reason": str(error)}


def _scheduled_wall(times, workers):
    finish = np.zeros(workers)
    for duration in times:
        worker = int(np.argmin(finish))
        finish[worker] += duration
    return float(finish.max(initial=0))


class PhysicalWorkflow:
    def __init__(self, config, output_dir, molecule, domain, flow, sources, hf, control, *,
                 setup_report=None, analytic_certificate=None, resume=False, progress=None):
        molecule = molecule_id(molecule, allow_unknown=True)
        validate_physical_config(config)
        if config["mode"] in ("paper", "development"):
            from .backends.prepare import validate_frozen_identity
            validate_frozen_identity(molecule, domain)
        self.config, self.settings, self.molecule = config, config["physical"], molecule
        self.code = int(molecule[1:]) if molecule.startswith("F") else 901
        self.domain, self.flow = domain, flow
        hf_cfg = effective_hf_config(config, molecule)
        hf_backend = hf_cfg.get("backend", "psi4")
        if hasattr(hf, "system"):
            self.target_identity = {"kind": "controlled_engineering_fixture", "rt_kcal_mol": config["rt_kcal_mol"],
                                    "coefficients": hf.system.target_coefficients.tolist()}
        else:
            tight = bool(hf_cfg.get("tight", False))
            self.target_identity = {"method": "wb97m-d3bj", "basis": "def2-tzvppd", "version": hf_cfg["version"],
                                    "temperature_kelvin": config["temperature_kelvin"], "rt_kcal_mol": config["rt_kcal_mol"],
                                    "charge": 0, "multiplicity": 1, "tight_numerical_settings": tight}
            if hf_backend != "psi4":
                self.target_identity.update(backend=hf_backend,
                                            auxbasis=hf_cfg.get("auxbasis", "def2-universal-jkfit"),
                                            grid=[175, 974] if tight else [99, 590])
        self.base = FrozenBase(flow, domain)
        self.certificate_inputs = {}
        for key in ("range_certificate", "regional_law_certificate", "reference_ranges", "runtime_certificate", "constant_contribution_certificate"):
            value = self.settings.get(key)
            if value is not None:
                raw = value if isinstance(value, dict) else json.loads(resolve_path(config, value).read_text(encoding="utf-8"))
                self.certificate_inputs[key] = raw.get(molecule, raw)
                if key in ("range_certificate", "regional_law_certificate", "reference_ranges") and self.certificate_inputs[key].get("coverage_error", 0) != 0:
                    raise RunError("unallocated_certificate_error", f"{key} 含未分配额度的额外统计错误")
        self.store = RunStore(output_dir, {"config": config, "molecule": molecule,
                                         "domain": getattr(domain, "record", None), "flow": flow.artifact_identity(),
                                         "target_identity": self.target_identity, "certificate_inputs": self.certificate_inputs})
        try:
            self.queries = QueryRunner(domain, sources, hf, control, Path(output_dir) / "queries", self.store.costs,
                                       rt=config["rt_kcal_mol"])
            self.queries.target_identity = self.target_identity
        except BaseException:
            self.store.close()
            raise
        self.directory = Path(output_dir)
        self.setup_report = setup_report
        self.analytic_certificate = analytic_certificate
        self.resume = resume
        self.progress = progress or (lambda message: None)
        self.seed = config["seed"]
        self._group_results = []

    def close(self):
        self.store.close()

    def _stage(self, name, operation, dependencies=()):
        self.progress(name)

        def measured():
            begin = time.perf_counter()
            success = False
            try:
                value = operation()
                success = True
            finally:
                event = self.store.costs.record(name, "stage_span", time.perf_counter() - begin,
                                               success=success, details={"resource_children_recorded_separately": True})
            if isinstance(value, dict):
                value["stage_event"] = event
            return value

        return self.store.stage(name, measured, dependencies=tuple(dependencies), resume_running=self.resume)

    def _query_data(self, group, role, count):
        if count % 8:
            raise ValueError("校准/验证批必须兼容四折及两区域等额")
        rows, ids, counters = [], [], []
        generator = random_stream(self.seed, self.code, group, role)
        offset = 4_000_000_000_000_000 + self.code * 10 ** 10 + group * 10 ** 8 + (0 if role == "calibration" else 5 * 10 ** 7)
        for region in (0, 1):
            batch = regional_sample(self.base, lambda y: np.empty((len(y), 0)), np.empty(0), region,
                count // 2, generator, max_proposals=self.config["limits"]["max_rejection_proposals"],
                chunk_size=256, start_id=offset + region * 10 ** 7, stream_id=f"{self.molecule}/g{group}/{role}/{region}")
            rows.append(batch.y)
            ids.append(batch.ids)
            counters.append(batch.counters)
        y, identifiers = np.concatenate(rows), np.concatenate(ids)
        source = self.queries.source_query(y, identifiers, role)
        raw_hf, log_f, report = self.queries.hf_values(y, role=role, establish_anchor=role == "calibration")
        data = CalibrationData(y, self.domain.region(y), log_f, self.base.log_pre(y),
            self.domain.log_jacobian(y), np.column_stack([source[i] for i in range(4)]), identifiers, role)
        path = self.directory / f"g{group}" / f"{role}.npz"
        save_data(path, data, hf_kcal_mol=raw_hf)
        atomic_json(path.with_suffix(".json"), {"role": role, "sampling": counters, "hf": report})
        return {"data": str(path), "queries": count, "role": role}

    def _range_certificate(self):
        item = self.certificate_inputs.get("range_certificate")
        if item is None:
            return None
        if item.get("domain") != getattr(self.domain, "record", None):
            raise RunError("range_domain_changed", "范围证书必须绑定当前完整域与flow状态")
        if item.get("target_identity") != self.target_identity:
            raise RunError("range_target_changed", "范围证书对应的HF目标、温度或数值设置不一致")
        if "flow_specification" in item and item["flow_specification"] != self.flow.specification():
            raise RunError("range_flow_changed", "范围证书对应的flow结构不一致")
        if item.get("flow_artifact") != self.flow.artifact_identity():
            raise RunError("range_flow_weights_changed", "范围证书未绑定当前实际flow权重")
        bounds = np.asarray(item["log_v_bounds"], float)
        if item.get("absolute_energy_zero"):
            bounds = bounds + self.queries.anchor["hf_kcal_mol"] / self.config["rt_kcal_mol"]
        elif item.get("energy_anchor_kcal_mol") != self.queries.anchor["hf_kcal_mol"]:
            raise RunError("range_anchor_changed", "范围证书需换算到当前统一能量零点")
        return WeightRangeCertificate(bounds, item["certificate_id"], item["provenance"])

    def _deployment_interval(self, group, candidate, certificate, raw_weights, regions, *, production_failed=False):
        if self.settings["interval_branch"] == "general":
            range_certificate = self._range_certificate()
            if production_failed:
                if range_certificate is None:
                    return {"population": Interval(0, 1, "missing_structural_fallback"),
                            "free_energy": Interval(-math.inf, math.inf, "missing_structural_fallback"),
                            "half_width": math.inf, "status": "missing_structural_fallback"}
                base = json.loads((self.directory / "stages" / f"g{group}-validation-constants.json").read_text())["certificates"]["base"]
                a = base["log_ratio_interval"]
                bounds = range_certificate.log_v_bounds
                low = float(a["low"]) + bounds[0, 0] - bounds[1, 1]
                high = float(a["high"]) + bounds[0, 1] - bounds[1, 0]
                from scipy.special import expit
                rt = self.config["rt_kcal_mol"]
                return {"population": Interval(float(expit(low)), float(expit(high))),
                        "free_energy": Interval(-rt * high, -rt * low), "half_width": rt * (high - low) / 2,
                        "status": "structural_fallback", "certificate_id": range_certificate.certificate_id}
            oscillation = None if range_certificate is None else (
                np.diff(range_certificate.log_v_bounds, axis=1).ravel() + 2 * np.sum(np.abs(candidate.alpha)))
            ratio = certificate.get("log_ratio_interval", {"low": -math.inf, "high": math.inf})
            return deployment_interval(raw_weights, regions, Interval(float(ratio["low"]), float(ratio["high"])),
                oscillations=oscillation, certificate_id=None if range_certificate is None else range_certificate.certificate_id,
                rt=self.config["rt_kcal_mol"])
        item = self.certificate_inputs["regional_law_certificate"]
        if item.get("domain") != self.domain.record or item.get("flow_artifact") != self.flow.artifact_identity():
            raise RunError("regional_law_identity_changed", "区域律证书未绑定当前实际域与flow")
        if item.get("target_identity") != self.target_identity:
            raise RunError("regional_law_target_changed", "区域律证书对应另一HF目标或温度")
        if self.molecule in REGIONAL_AMPLITUDES and tuple(item["amplitudes"]) != REGIONAL_AMPLITUDES[self.molecule]:
            raise RunError("regional_law_amplitudes_changed", "确认分子的区域律振幅与固定参数不一致")
        law = IndependentUniformLogLaw(tuple(item["amplitudes"]), item["certificate_id"], item["provenance"],
            (self.settings["calibration"] + self.settings["validation"]) // 2)
        calibration = load_data(self.directory / f"g{group}" / "calibration.npz")
        validation = load_data(self.directory / f"g{group}" / "validation.npz")
        cv = np.r_[calibration.log_f - calibration.log_pre, validation.log_f - validation.log_pre]
        cv_region = np.r_[calibration.region, validation.region]
        base_certificate = json.loads((self.directory / "stages" / f"g{group}-validation-constants.json").read_text())["certificates"]["base"]
        ratio = base_certificate["log_ratio_interval"]
        return regional_law_deployment_interval(cv, cv_region, raw_weights, regions,
            mass_intervals(base_certificate), mass_intervals(certificate), Interval(float(ratio["low"]), float(ratio["high"])),
            alpha_norm=float(np.sum(np.abs(candidate.alpha))), law=law, production_failed=production_failed,
            rt=self.config["rt_kcal_mol"])

    def _interior_boxes(self, seeds):
        if self.analytic_certificate is not None:
            return self.analytic_certificate
        from .backends.coordinates import certify_interior_boxes
        return certify_interior_boxes(self.domain, seeds,
            max_bisections=self.config["limits"].get("max_geometry_box_bisections", 52))

    def run_group(self, group):
        from .banks import BankManager
        folder = self.directory / f"g{group}"
        folder.mkdir(parents=True, exist_ok=True)

        def interior():
            rng = random_stream(self.seed, self.code, group, "dictionary")
            seeds = []
            for region in (0, 1):
                sampled = regional_sample(self.base, lambda y: np.empty((len(y), 0)), np.empty(0), region, 1, rng,
                    chunk_size=128, max_proposals=self.config["limits"].get("geometry_probe_proposals", 1_000_000))
                seeds.append(sampled.y[0])
            value = self._interior_boxes(np.asarray(seeds))
            atomic_json(folder / "interior_boxes.json", value)
            return value
        boxes = self._stage(f"g{group}-geometry-boxes", interior)
        banks = BankManager(self.base, folder / "banks", self.seed, self.code, group,
            {"looks": self.settings["bank_prefixes"], "dictionary_size": self.settings["dictionary_points"],
             "chunk_pairs": min(8192, self.settings["bank_prefixes"][0] // 4),
             "delta": self.settings["inference"]["constant_delta"] / (4 * 5 * 3 * 9),
             "point_tolerance": self.settings["constant_point_tolerance"]},
            boxes, self.queries.source_query)

        def infrastructure():
            prepared = banks.prepare_calibration_bank()
            atomic_json(folder / "dictionary.json", prepared["dictionary"].to_dict())
            save_data(folder / "optimization.npz", prepared["optimization"])
            return {"dictionary": str(folder / "dictionary.json"), "optimization": str(folder / "optimization.npz"),
                    "base_mass_point": prepared["base_mass_point"], "bank": prepared["initial_bank"]}
        infra = self._stage(f"g{group}-infrastructure", infrastructure, (f"g{group}-geometry-boxes",))
        dictionary = Dictionary.from_dict(json.loads(Path(infra["dictionary"]).read_text(encoding="utf-8")))
        calibration_info = self._stage(f"g{group}-calibration-queries", lambda: self._query_data(group, "calibration", self.settings["calibration"]),
                                       (f"g{group}-infrastructure",))
        calibration = load_data(calibration_info["data"])
        optimization = load_data(infra["optimization"])

        def fit():
            candidates, audit = fit_candidates(calibration, dictionary, optimization, infra["base_mass_point"],
                checkpoint_path=folder / "search", progress=lambda variant, index, total: self.progress(f"g{group}-search {variant} {index}/{total}") if index % 50 == 0 or index == total else None)
            atomic_json(folder / "search_audit.json", audit)
            return {"candidates": {key: value.to_dict() for key, value in candidates.items()}, "audit": audit}
        fitted = self._stage(f"g{group}-fit", fit, (f"g{group}-calibration-queries",))
        candidates = {key: Candidate.from_dict(value) for key, value in fitted["candidates"].items()}
        first_plans, last_plans, planning_attempts = {}, {}, []

        def planning_at(certificate_records, candidate):
            base_ci = mass_intervals(certificate_records["base"])
            candidate_ci = mass_intervals(certificate_records[candidate.name])
            if not certificate_records["base"].get("point_gate") or not certificate_records[candidate.name].get("point_gate"):
                return {"n_star": None, "status": "constant_precision_unresolved"}
            if any(x.low <= 0 for x in (*base_ci, *candidate_ci)):
                return {"n_star": None, "status": "nonpositive_constant_lower_bound"}
            return plan_sample_size(candidate, calibration, dictionary, candidate_ci, base_ci,
                molecule=self.molecule if self.molecule.startswith("F") else "F1",
                calibration_log_ratio_radius=certificate_records["base"]["point_error"], menu=self.settings["n_star_menu"])

        def planning_stop(certificate_records, look):
            for name, candidate in candidates.items():
                if name not in first_plans:
                    begin = time.perf_counter()
                    plan = planning_outcome(candidate, lambda: planning_at(certificate_records, candidate))
                    planning_attempts.append({"candidate": name, "look": look,
                        "seconds": time.perf_counter() - begin, "n_star": plan["n_star"]})
                    last_plans[name] = plan
                    if plan["n_star"] is not None:
                        first_plans[name] = {**plan, "calibration_look": look}
            return all(name in first_plans or candidate.status != "ok" for name, candidate in candidates.items())

        def certify_and_plan():
            result = banks.evaluate(candidates, "calibration_bank", stop_callback=planning_stop,
                stop_identity={"rule": "first_constant_and_sample_size", "menu": self.settings["n_star_menu"],
                    "calibration_data": str(calibration_info["data"]), "molecule": self.molecule})
            result.update(first_plans=first_plans, last_plans=last_plans, planning_attempts=planning_attempts)
            return result

        calibration_constants = self._stage(f"g{group}-calibration-constants", certify_and_plan, (f"g{group}-fit",))

        def freeze():
            plans = {}
            if "first_plans" in calibration_constants:
                first_plans.update(calibration_constants["first_plans"])
                last_plans.update(calibration_constants["last_plans"])
            else:
                first_plans.clear()
                for look, record in enumerate(calibration_constants["looks"]):
                    if planning_stop(record["certificates"], look):
                        break
            certs = calibration_constants["certificates"]
            for name, candidate in candidates.items():
                try:
                    plans[name] = first_plans[name] if name in first_plans else last_plans.get(name, {"n_star": None, "status": "constant_precision_unresolved"})
                except (ValueError, FloatingPointError, OverflowError, KeyError) as error:
                    plans[name] = {"n_star": None, "status": "planning_unresolved", "reason": str(error)}
                candidate.n_star = plans[name]["n_star"]
            return {"candidates": {key: value.to_dict() for key, value in candidates.items()}, "plans": plans,
                    "planning_attempts": calibration_constants.get("planning_attempts", planning_attempts),
                    "frozen_before_validation": True}
        frozen = self._stage(f"g{group}-freeze", freeze, (f"g{group}-calibration-constants",))
        candidates = {key: Candidate.from_dict(value) for key, value in frozen["candidates"].items()}
        val_info = self._stage(f"g{group}-validation-queries", lambda: self._query_data(group, "validation", self.settings["validation"]),
                              (f"g{group}-freeze",))
        validation = load_data(val_info["data"])
        val_constants = self._stage(f"g{group}-validation-constants", lambda: banks.evaluate(candidates, "validation_bank"),
                                   (f"g{group}-freeze",))

        def validate():
            certificate = self._range_certificate()
            certs = val_constants["certificates"]
            joint = build_validation_set(validation, dictionary, candidates,
                {name: mass_intervals(certs[name]) for name in candidates}, range_certificate=certificate,
                scope_groups=20) if all("intervals" in certs[name] for name in candidates) else None
            result = nested_adoption(candidates, joint)
            measured = result.get("validation_timings", {})
            comparisons = result.get("comparison_seconds", {})
            shared_time = measured.get("common", 0.0) + measured.get("raw_I", 0.0) + result.get("decision_common_seconds", 0.0)
            per = measured.get("per_candidate", {})
            ss_time = shared_time + per.get("base", 0.0) + per.get("ss", 0.0) + comparisons.get("ss_vs_base", 0.0)
            result["timing_seconds"] = {"ss": ss_time, "mv": ss_time + per.get("mv", 0.0)
                + sum(value for name, value in comparisons.items() if name.startswith("mv_vs_"))}
            result["constant_point_gate"] = val_constants["point_gate"]
            if not val_constants["point_gate"]:
                result["formal_precision_status"] = "constant_precision_unresolved"
            return result
        decision = self._stage(f"g{group}-adoption", validate, (f"g{group}-validation-queries", f"g{group}-validation-constants"))
        used_candidates = {name: candidates[name] for name in ("base", "ss", "mv")
                           if name in {decision["baseline"], decision["multiview"]}}
        production_constants = self._stage(f"g{group}-production-constants", lambda: banks.evaluate(used_candidates, "production_bank",
            method_requirements={"ss": {decision["baseline"]}, "mv": {decision["multiview"]}}),
                                          (f"g{group}-adoption",))
        def anchored_intervals():
            anchors = {}
            for method, chosen in (("ss", decision["baseline"]), ("mv", decision["multiview"])):
                start = time.perf_counter()
                candidate = candidates[chosen]
                interval = self._deployment_interval(group, candidate,
                    production_constants["certificates"][chosen], np.empty(0), np.empty(0, dtype=int), production_failed=True)
                anchors[method] = {"interval": interval, "seconds": time.perf_counter() - start}
            return anchors
        anchors = self._stage(f"g{group}-deployment-anchors", anchored_intervals, (f"g{group}-production-constants",))
        protocol = self._stage(f"g{group}-production-protocol", lambda: {
            "scheme": PRODUCTION_RNG_SCHEME, "seed": self.seed, "molecule_code": self.code, "group": group,
            "region_channels": [0, 1], "paired_methods_share_within_region": True},
            (f"g{group}-freeze", f"g{group}-adoption"))
        if protocol["scheme"] != PRODUCTION_RNG_SCHEME:
            raise RunError("production_protocol_changed", "已冻结生产随机流方案不同，不能混用新耦合证明")
        production = []
        for batch in range(self.settings["production_batches"]):
            name = f"g{group}-production-{batch}"
            try:
                result = self._stage(name, lambda batch=batch: self._production(group, batch, dictionary, candidates, decision, production_constants),
                                     (f"g{group}-adoption", f"g{group}-production-constants", f"g{group}-production-protocol"))
                if result.get("production_rng_scheme") != PRODUCTION_RNG_SCHEME:
                    raise RunError("production_protocol_changed", "旧生产产物不能充当当前独立区域随机流")
            except (RunError, FloatingPointError, RuntimeError, ValueError, OSError) as error:
                result = {"status": "failed", "group": group, "batch": batch, "reason": str(error),
                          "failure_retained": True, "stored_fallback_intervals": anchors}
                atomic_json(folder / f"production-{batch}-failure.json", result)
            production.append(result)
        result = {"group": group, "dictionary": dictionary.to_dict(), "candidates": frozen["candidates"],
                  "decision": decision, "production": production,
                  "production_constants": production_constants, "calibration_constants": calibration_constants,
                  "plans": frozen["plans"]}
        if self.settings.get("ablation_variants"):
            from .diagnostics_workflow import run_diagnostics
            result["diagnostics"] = self._stage(f"g{group}-diagnostics",
                lambda: run_diagnostics(calibration, dictionary, optimization, infra["base_mass_point"], candidates,
                    self.base, self.queries, folder / "diagnostics", self.settings, self.seed, self.code, group,
                    boxes, self.progress), (f"g{group}-freeze",))
        self._group_results.append(result)
        return result

    def _production(self, group, batch, dictionary, candidates, decision, constants):
        deployed = {"ss": candidates[decision["baseline"]], "mv": candidates[decision["multiview"]]}
        counts = {method: max(self.settings["production"], candidate.n_star or 0) for method, candidate in deployed.items()}
        functions = {method: CandidateFeatures(candidate, dictionary, self.base, self.queries, f"production/{method}")
                     for method, candidate in deployed.items()}
        regional = {method: {} for method in deployed}
        sampling_failures = []
        for region in (0, 1):
            rng = random_stream(self.seed, self.code, group, "production", batch, region=region)
            requested = {method: counts[method] * (candidate.k if region == 0 else 8 - candidate.k) // 8
                         for method, candidate in deployed.items()}
            if region == 1:
                for method, candidate in deployed.items():
                    feasible = [n for n in (self.settings["production"], candidate.n_star)
                                if n is not None and len(regional[method][0].y) >= n * candidate.k // 8]
                    requested[method] = (max(feasible) * (8 - candidate.k) // 8) if feasible else 0
            if not any(requested.values()):
                pair = [SampleBatch(np.empty((0, self.domain.dimension)), np.empty(0, int),
                                    {"pre_proposals": 0, "accepted": 0}, region) for _ in range(2)]
            else:
                try:
                    pair = coupled_regional_sample(self.base, functions["ss"], deployed["ss"].alpha, requested["ss"],
                        functions["mv"], deployed["mv"].alpha, requested["mv"], region, rng,
                        max_proposals=self.config["limits"]["max_rejection_proposals"], chunk_size=256,
                        start_id=region * 10 ** 10, stream_id=f"{self.molecule}/g{group}/b{batch}/R{region}/{PRODUCTION_RNG_SCHEME}")
                except SamplerFailed as error:
                    if not isinstance(error.partial, (list, tuple)) or len(error.partial) != 2:
                        raise
                    pair = error.partial
                    sampling_failures.append({"region": region, "error": str(error),
                        "methods": {method: {"status": sample.status, "failure": sample.failure,
                                              "accepted": len(sample.y), "requested": sample.requested}
                                    for method, sample in zip(("ss", "mv"), pair)}})
            for method, sample in zip(("ss", "mv"), pair):
                regional[method][region] = sample
                atomic_npz(self.directory / f"g{group}" / f"production-{batch}-{method}-region{region}-accepted.npz",
                    y=sample.y, sample_ids=sample.ids)
        ordered = {}
        for method, candidate in deployed.items():
            available = 8 * min(len(regional[method][0].y) // candidate.k,
                                len(regional[method][1].y) // (8 - candidate.k))
            feasible = [n for n in (self.settings["production"], candidate.n_star) if n is not None and n <= available]
            n = max(feasible, default=0)
            y, ids = np.empty((n, self.domain.dimension)), np.empty(n, dtype=np.int64)
            regions = (np.arange(n) % 8 >= candidate.k).astype(int)
            for region in (0, 1):
                rows = regions == region
                y[rows] = regional[method][region].y[:int(rows.sum())]
                ids[rows] = regional[method][region].ids[:int(rows.sum())]
            ordered[method] = (y, ids, regions, available)

        all_y = np.concatenate([ordered[method][0] for method in ("ss", "mv")])
        if len(all_y):
            raw_hf, all_log_f, report = self.queries.hf_values(all_y, role=f"production/g{group}/b{batch}", allow_partial=True)
        else:
            raw_hf, all_log_f = np.empty(0), np.empty(0)
            report = {"queries": [], "executed_calls": 0, "batch_wall_seconds": 0.0,
                      "reason": "no_complete_frozen_prefix_available"}
        geometry_keys = self.queries.geometry_ids(self.domain.to_cartesian(all_y))
        energies = {key: (raw, logf) for key, raw, logf in zip(geometry_keys, raw_hf, all_log_f)}
        query_times = {row["query_id"]: row["wall_seconds"] for row in report.get("queries", [])}
        results = {}
        for method, candidate in deployed.items():
            y, ids, regions, available = ordered[method]
            n = len(y)
            keys = self.queries.geometry_ids(self.domain.to_cartesian(y))
            log_f = np.asarray([energies[key][1] for key in keys])
            phi = functions[method](y)
            log_pre = self.base.log_pre(y) if n else np.empty(0)
            stopped = constants.get("method_stops", {}).get(method)
            cert = (constants["looks"][stopped]["certificates"][candidate.name]
                    if stopped is not None else constants["certificates"][candidate.name])
            path = self.directory / f"g{group}" / f"production-{batch}-{method}.npz"
            atomic_npz(path, y=y, sample_ids=ids, region=regions, log_f=log_f, log_pre=log_pre,
                       phi=phi, alpha=candidate.alpha, hf_kcal_mol=np.asarray([energies[key][0] for key in keys]),
                       hf_success=np.isfinite(log_f))
            endpoints = {}
            for endpoint, prefix in (("equal_budget", self.settings["production"]), ("equal_precision", candidate.n_star)):
                if prefix is None:
                    endpoints[endpoint] = {"status": "undecided", "reason": "no_nstar_frozen_on_calibration"}
                    continue
                if prefix > available or prefix > n:
                    endpoints[endpoint] = {"status": "failed", "n": prefix, "reason": "sampling_prefix_incomplete",
                        "available_balanced_prefix": available, "failure_retained": True}
                    continue
                if not np.isfinite(log_f[:prefix]).all():
                    endpoints[endpoint] = {"status": "failed", "n": prefix, "reason": "hf_failure_in_frozen_prefix",
                        "failed_query_ids": [keys[i] for i in np.flatnonzero(~np.isfinite(log_f[:prefix]))],
                        "failure_retained": True}
                    continue
                postprocess_started = time.perf_counter()
                prefix_log_pre = self.base.log_pre(y[:prefix])
                estimate = stratified_estimate(log_f[:prefix], prefix_log_pre, phi[:prefix], regions[:prefix],
                    candidate.alpha, cert["estimates"], k=candidate.k, rt=self.config["rt_kcal_mol"])
                interval = self._deployment_interval(group, candidate, cert,
                    log_f[:prefix] - prefix_log_pre + phi[:prefix] @ candidate.alpha, regions[:prefix])
                postprocess_seconds = time.perf_counter() - postprocess_started
                anchor_record = json.loads((self.directory / "stages" / f"g{group}-deployment-anchors.json").read_text())
                postprocess_seconds += anchor_record[method]["seconds"]
                timing = [prefix_sampling_cost(regional[method][region], int(np.sum(regions[:prefix] == region))) for region in (0, 1)]

                hf_wall = _scheduled_wall([query_times[key] for key in keys[:prefix]], getattr(getattr(self.queries.hf, "config", None), "workers", 1))
                endpoints[endpoint] = {"status": "complete", "n": prefix, "estimate": estimate, "interval": interval,
                    "sampling_cost": timing, "hf_schedule_replay_seconds": hf_wall,
                    "postprocess_seconds": postprocess_seconds,
                    "hf_query_ids": keys[:prefix], "hf_workers": getattr(getattr(self.queries.hf, "config", None), "workers", 1),
                    "timing_status": "reconstructed_from_measured_events_requires_run_certificate",
                    "extra_study_points": n - prefix}
            results[method] = {"candidate": candidate.name, "quota_k": candidate.k, "n_star": candidate.n_star,
                               "data": str(path), "endpoints": endpoints, "available_balanced_prefix": available}
        complete = all(endpoint["status"] != "failed" for method in results.values() for endpoint in method["endpoints"].values())
        anchors = json.loads((self.directory / "stages" / f"g{group}-deployment-anchors.json").read_text())
        return {"status": "complete" if complete else "partially_failed", "group": group, "batch": batch, "methods": results,
                "hf_report": report, "shared_hf_geometries": len(all_y) - len(set(geometry_keys)),
                "paired_dependency_retained": True, "production_rng_scheme": PRODUCTION_RNG_SCHEME,
                "sampling_failures": sampling_failures, "stored_fallback_intervals": anchors}

    def run(self):
        try:
            groups = []
            for group in range(self.settings["groups"]):
                try:
                    groups.append(self.run_group(group))
                except Exception as error:
                    failure = {"group": group, "status": "failed", "reason": str(error), "failure_retained": True}
                    atomic_json(self.directory / f"g{group}" / "failure.json", failure)
                    groups.append(failure)
            result = {"molecule": self.molecule, "molecule_label": molecule_label(self.molecule), "purpose": self.config["mode"], "groups": groups,
                "costs": self.store.costs.summary(),
                "status": "complete" if all("decision" in group and all(batch.get("status") == "complete"
                    for batch in group["production"]) for group in groups) else "completed_with_failures",
                "scientific_status": "unresolved_until_joint_gates_confirmed"}
            if len(self._group_results) == self.settings["groups"]:
                try:
                    result["reference"] = self._stage("common-reference", self._reference,
                        tuple(f"g{group}-freeze" for group in range(self.settings["groups"])))
                except Exception as error:
                    result["reference"] = {"status": "failed", "reason": str(error), "failure_retained": True}
                    result["status"] = "completed_with_failures"
            else:
                result["reference"] = {"status": "undecided", "reason": "冻结候选组不完整，无法生成参考"}
            result["costs"] = self.store.costs.summary()
            atomic_json(self.directory / "result.json", result)
            from .cost_workflow import compile_costs
            result["deployment_costs"] = compile_costs(self.directory, self.setup_report, self.settings)
            atomic_json(self.directory / "result.json", result)
            return result
        finally:
            self.close()

    def _reference(self, *, min_hf_points=None):
        from .reference_workflow import run_reference
        states, diagnostics = [], []
        for group in self._group_results:
            dictionary = Dictionary.from_dict(group["dictionary"])
            candidates = {k: Candidate.from_dict(v) for k, v in group["candidates"].items()}
            for method, decision_key in (("ss", "baseline"), ("mv", "multiview")):
                candidate = candidates[group["decision"][decision_key]]
                function = CandidateFeatures(candidate, dictionary, self.base, self.queries, "reference_sources")
                bank = group["production_constants"]
                look = bank.get("method_stops", {}).get(method)
                constant = bank["looks"][look]["certificates"][candidate.name] if look is not None else bank["certificates"][candidate.name]
                states.append({"id": f"g{group['group']}/{method}", "candidate": candidate,
                    "features_fn": function, "constant": constant})
            diagnostic = group.get("diagnostics")
            if diagnostic:
                for name, specification in diagnostic["candidates"].items():
                    candidate = Candidate.from_dict(specification)
                    if candidate.status != "ok" or name not in diagnostic["constants"].get("certificates", {}):
                        diagnostics.append({"id": f"g{group['group']}/diagnostic/{name}", "candidate": candidate,
                            "reference_evaluable": False, "reason": "candidate_or_constant_unresolved"})
                        continue
                    function = CandidateFeatures(candidate, dictionary, self.base, self.queries, "reference_diagnostic_sources")
                    diagnostics.append({"id": f"g{group['group']}/diagnostic/{name}", "candidate": candidate,
                        "features_fn": function, "constant": diagnostic["constants"]["certificates"][name]})
        reference_settings = dict(self.settings)
        reference_settings["max_rejection_proposals"] = self.config["limits"]["max_rejection_proposals"]
        if "reference_ranges" in self.certificate_inputs:
            reference_settings["reference_ranges"] = self.certificate_inputs["reference_ranges"]
        return run_reference(self.base, states, self.queries, self.directory / "reference", reference_settings,
            self.seed, molecule_code=self.code, progress=self.progress,
            base_mass=self._group_results[0]["calibration_constants"]["certificates"]["base"],
            interior_boxes=json.loads((self.directory / "g0" / "interior_boxes.json").read_text(encoding="utf-8")),
            diagnostics=diagnostics, min_hf_points=min_hf_points)

    def extend_reference(self, min_hf_points):
        try:
            result_path = self.directory / "result.json"
            if not result_path.exists():
                raise RunError("molecule_result_missing", "分子运行尚未完成，无法扩增参考样本")
            result = json.loads(result_path.read_text(encoding="utf-8"))
            self._group_results = [
                group for group in result.get("groups", [])
                if isinstance(group, dict) and "decision" in group and "dictionary" in group
            ]
            if len(self._group_results) != self.settings["groups"]:
                raise RunError("frozen_groups_incomplete", "冻结候选组不完整，无法扩增参考样本")
            target_n = int(min_hf_points)
            updated_ref = self._stage(
                f"common-reference-{target_n}",
                lambda: self._reference(min_hf_points=target_n),
                ("common-reference",),
            )
            atomic_json(self.directory / "stages" / "common-reference.json", updated_ref)
            result["reference"] = updated_ref
            result["costs"] = self.store.costs.summary()
            atomic_json(result_path, result)
            from .cost_workflow import compile_costs
            result["deployment_costs"] = compile_costs(self.directory, self.setup_report, self.settings)
            atomic_json(result_path, result)
            return result
        finally:
            self.close()
