from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from .config import load_config, load_preset
from .examples import AnalyticSystem
from .physical_workflow import PhysicalWorkflow
from .runtime import atomic_json
from .sampling import BoxSplineFlow, FABTrainer


def run_demo(output_dir, *, config_path=None, resume=False, progress=None):
    progress = progress or (lambda message: None)
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    config = load_config(config_path) if config_path else load_preset("example")
    fixture_started = time.perf_counter()
    system = AnalyticSystem()
    fixture_setup_seconds = time.perf_counter() - fixture_started
    config["rt_kcal_mol"] = system.rt
    torch.set_num_threads(1)
    configuration = output / "configuration.json"
    if configuration.exists():
        if json.loads(configuration.read_text(encoding="utf-8")) != config:
            raise ValueError("工程示例配置已改变，请使用新的输出目录")
        if not resume:
            raise ValueError("工程示例目录已有冻结输入，请加 --resume")
    else:
        atomic_json(configuration, config)
    mechanism_file = output / "mechanism.json"
    if mechanism_file.exists():
        mechanism = json.loads(mechanism_file.read_text(encoding="utf-8"))
    else:
        from .mechanism.example import run_controlled_example
        progress("运行有限谱、512维相关训练噪声与独立确认工程例")
        mechanism = run_controlled_example(output / "mechanism")
        atomic_json(mechanism_file, mechanism)
    flow_dir = output / "flow"
    flow_dir.mkdir(exist_ok=True)
    setup_started = time.perf_counter()
    flow = BoxSplineFlow(system.domain.lower, system.domain.upper, system.domain.periodic, config["flow"])
    trainer = FABTrainer(flow, lambda y: system.torch_log_target(y, source=3), config["fab"],
        target_identity={"kind": system.purpose, "domain": system.domain.record,
                         "source": "analytic_off24_role", "coefficients": system.source_coefficients[3].tolist()})
    checkpoint = flow_dir / "checkpoint.pt"
    if checkpoint.exists():
        trainer.resume(checkpoint)
    if trainer.iteration < trainer.config.iterations:
        progress("运行真实周期RQS、AIS/HMC和8次优先重放更新")
        trainer.train(checkpoint, callback=lambda row: progress(row))
    trainer.flow.save(flow_dir / "flow.pt")
    setup = {"status": "frozen", "purpose": system.purpose, "domain": system.domain.record,
             "counters": trainer.counters, "iterations": trainer.iteration,
             "process_seconds": time.perf_counter() - setup_started + fixture_setup_seconds,
             "flow_artifact": trainer.flow.artifact_identity()}
    if (flow_dir / "report.json").exists():
        previous_setup = json.loads((flow_dir / "report.json").read_text(encoding="utf-8"))
        if previous_setup.get("status") == "frozen" and previous_setup.get("flow_artifact") == setup["flow_artifact"]:
            setup = previous_setup
    atomic_json(flow_dir / "report.json", setup)
    workflow = PhysicalWorkflow(config, output / "physical", "analytic", system.domain, trainer.flow,
        system.source_adapters, system.hf, system.source_adapters[3], setup_report=setup,
        analytic_certificate=system.certificates(), resume=resume, progress=progress)
    physical = workflow.run()
    truth = system.reference()
    atomic_json(output / "independent_analytic_reference.json", truth)
    checks = {"mechanism": mechanism.get("status") == "complete",
              "full_geometry_dimensions": system.domain.dimension == 3 * system.domain.n_atoms - 6,
              "full_flow_layers": config["flow"]["layers"] == 12,
              "rbf_count": config["physical"]["rbf_centers"] == 128,
              "physical_pipeline": physical["status"] == "complete"}
    results = []
    for group in physical["groups"]:
        if "production" not in group:
            continue
        audit_path = output / "physical" / f"g{group['group']}" / "search_audit.json"
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        checks[f"full_grid_group_{group['group']}"] = audit["grid_size"] == 756 and audit["attempted_fits"] == 6050
        for batch in group["production"]:
            if batch["status"] != "complete":
                checks["production_completed"] = False
                continue
            for method, result in batch["methods"].items():
                estimate = result["endpoints"]["equal_budget"]["estimate"]
                p, f = estimate["population"], estimate["free_energy"]
                checks[f"finite_{method}_g{group['group']}_b{batch['batch']}"] = 0 < p < 1 and np.isfinite(f)
                results.append({"method": method, "population": p, "free_energy": f,
                                "population_error": p - truth["p"],
                                "free_energy_error": f - truth["free_energy"]})
    result = {"purpose": system.purpose, "status": "complete" if all(checks.values()) else "failed",
              "checks": checks, "production": results,
              "true_population": truth["p"], "true_free_energy": truth["free_energy"],
              "reference_status": physical.get("reference", {}).get("status"),
              "scientific_claim": "本例验证完整算法与失败出口，不替代分子DFT结果、正式功效或全域证书",
              "result_path": str(output / "result.json"), "physical_result_path": str(output / "physical" / "result.json")}
    atomic_json(output / "result.json", result)
    return result
