from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from .config import effective_hf_config, load_config, preflight, resolve_path, validate_physical_config
from .runtime import atomic_json, json_value
from .molecules import molecule_id, molecule_label, MOLECULE_CHOICES


def emit(value):
    print(json.dumps(json_value(value), ensure_ascii=False, indent=2, allow_nan=False), flush=True)


def progress(message):
    print(str(message), file=sys.stderr, flush=True)


def _sources(config, domain):
    from .backends.potentials import SourcePanel
    manifest = json.loads(json.dumps(config["sources"]))
    for item in manifest.values():
        if "path" in item:
            item["path"] = str(resolve_path(config, item["path"]))
        if "paths" in item:
            item["paths"] = [str(resolve_path(config, path)) for path in item["paths"]]
    return SourcePanel(manifest, domain.atomic_numbers, config.get("device", "cpu")), manifest


def flow_train(config, molecule, output, *, resume=False, steps=None):
    started = time.perf_counter()
    molecule = molecule_id(molecule)
    validate_physical_config(config)
    import torch
    from .backends.coordinates import MolecularDomain
    from .backends.potentials import MACEPotential
    from .sampling import BoxSplineFlow, FABTrainer
    from .sampling.training import molecular_log_target
    entry = next((m for m in config["molecules"] if m["id"] == molecule), None)
    if entry is None:
        raise ValueError("分子不在当前固定面板")
    domain_path = resolve_path(config, entry["domain"])
    domain = MolecularDomain.from_json(domain_path)
    from .backends.prepare import read_xyz, validate_frozen_identity
    validate_frozen_identity(molecule, domain)
    source_spec = dict(config["sources"]["off24-medium"])
    if (source_spec.get("release"), source_spec.get("size")) != ("MACE-OFF24", "medium"):
        raise ValueError("公共FAB目标必须为冻结MACE-OFF24 medium")
    source_path = resolve_path(config, source_spec["path"])
    target = MACEPotential(source_path, domain.atomic_numbers, config.get("device", "cpu"), "off24-medium")
    import hashlib
    with source_path.open("rb") as stream:
        source_spec["artifact_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    flow = BoxSplineFlow(domain.lower, domain.upper, domain.periodic, config["flow"]).to(config.get("device", "cpu"))
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / "checkpoint.pt"
    warmstart_path = output / "warmstart.json"
    warmstart_report = None
    if checkpoint.exists():
        if not resume:
            raise ValueError("已有flow断点，请使用 --resume")
        if warmstart_path.exists():
            warmstart_report = json.loads(warmstart_path.read_text(encoding="utf-8"))
    else:
        from .sampling.training import warmstart_flow_on_domain
        xtb_dir = domain_path.parent / "xtb"
        seed_xyz = []
        if xtb_dir.is_dir():
            summary_path = xtb_dir / "summary.json"
            if summary_path.is_file():
                records = [
                    row for row in json.loads(summary_path.read_text(encoding="utf-8")).get("records", [])
                    if row.get("status") == "completed" and (xtb_dir / row["name"] / "xtbopt.xyz").is_file()
                ]
                records.sort(key=lambda row: (row["energy_hartree"], row["name"]))
                for row in records:
                    seed_xyz.append(read_xyz(xtb_dir / row["name"] / "xtbopt.xyz", domain.symbols))
            else:
                for path in sorted(xtb_dir.glob("conf-*/xtbopt.xyz")):
                    seed_xyz.append(read_xyz(path, domain.symbols))
        warmstart_report = warmstart_flow_on_domain(
            flow, domain, seed_conformers_xyz=seed_xyz or None, seed=flow.config.seed
        )
        atomic_json(warmstart_path, warmstart_report)
    trainer = FABTrainer(flow, molecular_log_target(domain, target, config["rt_kcal_mol"]),
        config["fab"], target_identity={"domain": domain.record, "source": source_spec, "rt": config["rt_kcal_mol"]})
    if checkpoint.exists():
        trainer.resume(checkpoint)
    try:
        trainer.train(checkpoint, steps=steps, callback=lambda row: progress(row))
    finally:
        with (output / "attempts.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"process_seconds": time.perf_counter() - started,
                "iteration": trainer.iteration, "completed": trainer.iteration == trainer.config.iterations}, ensure_ascii=False) + "\n")
    status = "frozen" if trainer.iteration == trainer.config.iterations else "training_incomplete"
    if status == "frozen":
        trainer.flow.save(output / "flow.pt")
    report = {"status": status, "molecule": molecule, "molecule_label": molecule_label(molecule), "iterations": trainer.iteration,
              "counters": trainer.counters, "source_events": target.events,
              "warmstart": warmstart_report,
              "domain": domain.record, "configuration": config,
              "flow": str(output / "flow.pt") if status == "frozen" else None,
              "flow_artifact": trainer.flow.artifact_identity() if status == "frozen" else None,
              "process_seconds": sum(json.loads(row)["process_seconds"] for row in (output / "attempts.jsonl").read_text().splitlines())}
    preparation = domain_path.parent / "preparation-report.json"
    report["preparation"] = json.loads(preparation.read_text()) if preparation.exists() else None
    report["setup_scope"] = "complete_preparation_and_flow" if preparation.exists() else "setup_scope_unresolved"
    atomic_json(output / "report.json", report)
    return report


def physical_run(config, output, molecule=None, resume=False):
    if molecule is not None:
        molecule = molecule_id(molecule)
    validate_physical_config(config)
    import torch
    from .backends import build_hf_backend
    from .backends.coordinates import MolecularDomain
    from .backends.xtb import GFN2Energy
    from .physical_workflow import PhysicalWorkflow
    from .sampling import BoxSplineFlow
    torch.set_num_threads(config.get("threads", 4))
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    binding = output / "panel-inputs.json"
    if binding.exists() and json.loads(binding.read_text(encoding="utf-8")) != config:
        raise ValueError("固定面板配置已经改变，不能把不同运行合并成同一面板")
    if not binding.exists():
        atomic_json(binding, config)
    panel_path = output / "panel-results.json"
    results = json.loads(panel_path.read_text(encoding="utf-8")) if panel_path.exists() else {}

    def _build_molecule_workflow(entry, *, resume_flag):
        name = entry["id"]
        startup_started = time.perf_counter()
        domain = MolecularDomain.from_json(resolve_path(config, entry["domain"]))
        from .backends.prepare import validate_frozen_identity
        validate_frozen_identity(name, domain)
        sources, _ = _sources(config, domain)
        flow = BoxSplineFlow.load(resolve_path(config, entry["flow"]), config.get("device", "cpu"))
        flow_report = json.loads(resolve_path(config, entry["flow_report"]).read_text(encoding="utf-8"))
        if flow_report["status"] != "frozen" or flow_report["domain"] != domain.record:
            raise ValueError("公共flow未冻结或对应不同物理域")
        if flow_report.get("flow_artifact") != flow.artifact_identity():
            raise ValueError("公共flow文件与冻结报告绑定的实际参数不一致")
        root = Path(output) / name
        hf_config = effective_hf_config(config, name)
        hf_config["python"] = str(resolve_path(config, hf_config["python"]))
        hf = build_hf_backend(domain, hf_config, root / "hf")
        control = (None if config["physical"]["reference_mode"] == "importance" else
            GFN2Energy(str(resolve_path(config, config["xtb"]["executable"])), domain.atomic_numbers,
                root / "gfn2", threads=config["xtb"].get("threads", 1), workers=config["xtb"].get("workers", 1)))
        startup_path = root / "physical-startup.json"
        startups = json.loads(startup_path.read_text()) if startup_path.exists() else []
        startups.append({"seconds": time.perf_counter() - startup_started,
                         "scope": "domain_source_models_flow_and_oracle_initialization"})
        atomic_json(startup_path, startups)
        setup_report = dict(flow_report)
        setup_report["cold_start_wall_seconds"] = flow_report["process_seconds"] + sum(row["seconds"] for row in startups)
        setup_report["physical_startups"] = startups
        return PhysicalWorkflow(config, root, name, domain, flow, sources.sources, hf, control,
            setup_report=setup_report, resume=resume_flag, progress=progress)

    executed = False
    entries_by_id = {entry["id"]: entry for entry in config["molecules"]}
    for entry in config["molecules"]:
        name = entry["id"]
        if molecule is not None and name != molecule:
            continue
        executed = True
        workflow = _build_molecule_workflow(entry, resume_flag=resume)
        results[name] = workflow.run()
        atomic_json(panel_path, results)
    if not executed:
        raise ValueError("没有匹配的固定面板分子")
    atomic_json(panel_path, results)
    from .panel_workflow import evaluate_panel, reference_extension_candidates
    inference = evaluate_panel(results, config)
    if molecule is None:
        raw_prefixes = config["physical"].get("reference_hf_prefixes") or [config["physical"]["reference_hf"]]
        for _ in range(max(0, len(raw_prefixes) - 1)):
            candidates = reference_extension_candidates(results, inference, config)
            if not candidates:
                break
            for name, next_n in candidates.items():
                workflow = _build_molecule_workflow(entries_by_id[name], resume_flag=True)
                results[name] = workflow.extend_reference(next_n)
                atomic_json(panel_path, results)
            inference = evaluate_panel(results, config)
    atomic_json(output / "panel-inference.json", inference)
    return {"molecules": {m: row["status"] for m, row in results.items()}, "result": str(panel_path),
            "molecule_labels": {m: molecule_label(m) for m in results},
            "panel_status": inference["status"], "panel_inference": str(output / "panel-inference.json")}


def mechanism_stage(args):
    from .mechanism import SearchBudget, calibrate_pivot, run_fit_stage, run_calibration_stage, run_confirmation_branches
    from .mechanism.config import validate_joint_mechanism_configs, spectral_config_from_dict
    configs = {config["molecule"]: config for config in map(load_config, args.config)}
    validate_joint_mechanism_configs(configs)
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=True)
    frozen = {name: {"fit": str(resolve_path(c, f"outputs/mechanism/{name}/fit.npz")),
                     "reference": str(resolve_path(c, f"outputs/mechanism/{name}/ref.npz"))} for name, c in configs.items()}
    settings = configs["aspirin"]["inference"]
    if args.command == "mechanism-pivot":
        result = calibrate_pivot(settings["fit_pivot_seed"], checkpoint=root / "pivot-state.json")
        atomic_json(root / "fit-pivot.json", result)
        return result
    max_boxes = settings["max_boxes"] if args.max_boxes is None else args.max_boxes
    if not 0 <= max_boxes <= 2 ** 20:
        raise ValueError("--max-boxes须在0至2^20之间；降低预算仅会保留相应未决")
    budget = SearchBudget(max_boxes=max_boxes,
        max_seconds=3600 * settings["max_core_hours"], max_memory_bytes=settings["max_memory_bytes"])
    pivot = json.loads((root / "fit-pivot.json").read_text(encoding="utf-8"))
    if args.command == "mechanism-fit":
        return run_fit_stage(frozen, root / "fit", pivot, budget=budget,
            spectral_config=spectral_config_from_dict(configs["aspirin"]["spectral"]))
    if args.command == "mechanism-calibrate":
        return run_calibration_stage(frozen,
            {name: str(resolve_path(c, c["data_dir"]) / "calibration.npz") for name, c in configs.items()},
            root / "fit" / "zero_hf_predictions.json", root / "calibration", pivot, budget=budget)
    inputs = {name: {"test": str(resolve_path(c, f"outputs/mechanism/{name}/test.npz")),
        "reference": frozen[name]["reference"], "labels": str(resolve_path(c, c["data_dir"]) / "sealed_labels.npz")}
        for name, c in configs.items()}
    return run_confirmation_branches(inputs,
        {"zero_hf": root / "fit" / "zero_hf_predictions.json",
         "hf_calibrated": root / "calibration" / "hf_calibrated_predictions.json"}, root / "confirmation", budget=budget)


def parser():
    p = argparse.ArgumentParser(prog="corrective-fusion", description="按当前论文执行机制预测与独立物理估计；不会自动下载权重。")
    sub = p.add_subparsers(dest="command", required=True)
    doctor = sub.add_parser("doctor", help="只读检查依赖与正式输入")
    doctor.add_argument("config")
    doctor.add_argument("--without-flows", action="store_true")
    demo = sub.add_parser("demo", help="完整算法的可知目标工程例，不产生正式论文结果")
    demo.add_argument("--output", default="outputs/demo")
    demo.add_argument("--resume", action="store_true")
    demo.add_argument("--config", default=None)
    prepare = sub.add_parser("prepare-mechanism", help="固定原始数据分割并分别保存标签角色")
    prepare.add_argument("config")
    jobs = sub.add_parser("training-jobs", help="列出正式真实训练任务，不运行")
    jobs.add_argument("config")
    train = sub.add_parser("train-mechanism", help="执行选定的MACE副本")
    train.add_argument("config")
    choice = train.add_mutually_exclusive_group(required=True)
    choice.add_argument("--job-index", type=int)
    choice.add_argument("--all", action="store_true")
    train.add_argument("--resume", action="store_true")
    train.add_argument("--extend", action="store_true")
    predict = sub.add_parser("predict-mechanism", help="对已成熟训练副本逐点推理并组装角色张量")
    predict.add_argument("config")
    predict.add_argument("--role", choices=("ref", "fit", "test", "development"), required=True)
    for command in ("mechanism-pivot", "mechanism-fit", "mechanism-calibrate", "mechanism-confirm"):
        command_parser = sub.add_parser(command)
        command_parser.add_argument("--config", nargs=2, required=True)
        command_parser.add_argument("--output", default="outputs/mechanism/joint")
        command_parser.add_argument("--max-boxes", type=int, default=None)
    prepare_physics = sub.add_parser("prepare-physical", help="ETKDGv3、GFN2-xTB与全维域冻结")
    prepare_physics.add_argument("molecule", type=molecule_id, choices=MOLECULE_CHOICES)
    prepare_physics.add_argument("--output", required=True)
    prepare_physics.add_argument("--xtb", required=True)
    prepare_physics.add_argument("--threads", type=int, default=4)
    flow = sub.add_parser("train-flow", help="真实FAB-buffer采样器训练及恢复")
    flow.add_argument("config")
    flow.add_argument("--molecule", type=molecule_id, choices=MOLECULE_CHOICES, required=True)
    flow.add_argument("--output", required=True)
    flow.add_argument("--resume", action="store_true")
    flow.add_argument("--steps", type=int, default=None)
    physical = sub.add_parser("physical", help="校准、验证回退、生产和独立参考")
    physical.add_argument("config")
    physical.add_argument("--output", default="outputs/physical")
    physical.add_argument("--molecule", type=molecule_id, choices=MOLECULE_CHOICES, default=None)
    physical.add_argument("--resume", action="store_true")
    summary = sub.add_parser("summarize", help="从原始运行产物计算固定面板点汇总和正式门，不启动查询")
    summary.add_argument("config")
    summary.add_argument("--input", default="outputs/physical/panel-results.json")
    summary.add_argument("--certificates", default=None)
    summary.add_argument("--output", default="outputs/physical/panel-inference.json")
    constants = sub.add_parser("certify-constants", help="从原始bank和基本分区范围计算归一化常数的全流程误差界")
    source = constants.add_mutually_exclusive_group(required=True)
    source.add_argument("--request", default=None)
    source.add_argument("--run-dir", default=None)
    constants.add_argument("--partition", default=None)
    constants.add_argument("--method", choices=("ss", "mv"), default=None)
    constants.add_argument("--endpoint", choices=("equal_budget", "equal_precision"), default="equal_budget")
    constants.add_argument("--output", required=True)
    reachable = sub.add_parser("verify-reachability", help="从原生flow/domain和原始X执行全Uniform盒可达性检查")
    reachable.add_argument("--run-dir", required=True)
    reachable.add_argument("--uniform-tree", default=None, help="精确有理二分树；不接受手填状态或范围")
    reachable.add_argument("--flow", default=None, help="仅覆盖源文件路径；仍须匹配冻结flow实际参数")
    reachable.add_argument("--max-groups", type=int, default=None, help="诊断预算；未处理组仍为未决")
    reachable.add_argument("--output", required=True)
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        if args.command == "doctor":
            result = preflight(load_config(args.config), include_flows=not args.without_flows)
            from importlib.metadata import version, PackageNotFoundError
            result["dependencies"] = {}
            for dependency in ("numpy", "scipy", "torch", "normflows", "mace-torch", "mpmath", "rdkit"):
                try:
                    result["dependencies"][dependency] = version(dependency)
                except PackageNotFoundError:
                    result["dependencies"][dependency] = "未安装"
        elif args.command == "demo":
            from .demo import run_demo
            result = run_demo(args.output, config_path=args.config, resume=args.resume, progress=progress)
        elif args.command in ("prepare-mechanism", "training-jobs", "train-mechanism", "predict-mechanism"):
            from .mechanism.data import prepare_rmd17, prepare_3bpa, training_jobs
            from .mechanism.training import train, predict, assemble_outputs
            from .mechanism.config import validate_mechanism_config
            config = load_config(args.config)
            validate_mechanism_config(config)
            molecule = config["molecule"]
            data_dir = resolve_path(config, config["data_dir"])
            jobs = ([{"molecule": "ethanol", "role": "development", "replica": replica, "width": width}
                     for replica in range(4) for width in (32, 48, 64, 96, 128)] if molecule == "ethanol"
                    else training_jobs(molecule, config.get("conditional_aspirin", False), root_seed=config["root_seed"]))
            if args.command == "prepare-mechanism":
                result = (prepare_3bpa(resolve_path(config, config["data"]["train"]), resolve_path(config, config["data"]["test"]), data_dir, seed=config["root_seed"])
                    if molecule == "3bpa" else prepare_rmd17(resolve_path(config, config["data"]["rmd17"]), data_dir, molecule, seed=config["root_seed"]))
            elif args.command == "training-jobs":
                result = {"jobs": jobs, "count": len(jobs)}
            else:
                root = resolve_path(config, config["training_dir"])
                if args.command == "train-mechanism":
                    if not args.all and not 0 <= args.job_index < len(jobs):
                        raise ValueError(f"--job-index 必须在 0 至 {len(jobs) - 1} 之间，收到 {args.job_index}")
                    selected = jobs if args.all else [jobs[args.job_index]]
                    result = []
                    for job in selected:
                        path = root / f"{job['role']}-r{job['replica']:02d}-c{job['width']}"
                        settings = {**config["train"], **job, "molecule": molecule, "data_dir": str(data_dir),
                                    "root_seed": config["root_seed"],
                                    "conditional_aspirin": config.get("conditional_aspirin", False), "extend": args.extend}
                        settings["epochs"] = 6000 if args.extend else 3000
                        result.append(train(settings, path, resume=args.resume))
                else:
                    selected = [job for job in jobs if job["role"] == args.role]
                    paths = [root / f"{j['role']}-r{j['replica']:02d}-c{j['width']}" for j in selected]
                    for path in paths:
                        predict(path, data_dir, device=config["train"].get("device", "cuda"))
                    output = resolve_path(config, f"outputs/mechanism/{molecule}/{args.role}.npz")
                    result = assemble_outputs(paths, data_dir, output, args.role)
        elif args.command.startswith("mechanism-"):
            result = mechanism_stage(args)
        elif args.command == "prepare-physical":
            from .backends.prepare import prepare_conformers, optimize_xtb, freeze_domain
            started = time.perf_counter()
            success = False
            try:
                prepare_conformers(args.molecule, args.output)
                optimize_xtb(args.output, args.xtb, threads=args.threads)
                domain = freeze_domain(args.output)
                result = {"domain": domain.record, "path": str(Path(args.output) / "domain.json")}
                success = True
            finally:
                destination = Path(args.output)
                destination.mkdir(parents=True, exist_ok=True)
                attempts = destination / "preparation-attempts.jsonl"
                with attempts.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps({"process_seconds": time.perf_counter() - started, "success": success}) + "\n")
                records = [json.loads(row) for row in attempts.read_text().splitlines()]
                atomic_json(destination / "preparation-report.json", {"attempts": records,
                    "process_seconds": sum(row["process_seconds"] for row in records), "status": "complete" if success else "failed"})
        elif args.command == "train-flow":
            result = flow_train(load_config(args.config), args.molecule, args.output, resume=args.resume, steps=args.steps)
        elif args.command == "summarize":
            from .panel_workflow import evaluate_panel
            config = load_config(args.config)
            validate_physical_config(config)
            raw = json.loads(Path(args.input).read_text(encoding="utf-8"))
            certificate = json.loads(Path(args.certificates).read_text(encoding="utf-8")) if args.certificates else None
            result = evaluate_panel(raw, config, certificate)
            atomic_json(args.output, result)
        elif args.command == "verify-reachability":
            from .reachability import verify_run_reachability
            tree = json.loads(Path(args.uniform_tree).read_text(encoding="utf-8")) if args.uniform_tree else None
            result = verify_run_reachability(args.run_dir, uniform_tree=tree,
                flow_path=args.flow, max_groups=args.max_groups, output=args.output)
        elif args.command == "certify-constants":
            from .constant_effect import prepare_constant_effect_request, run_constant_effect_request
            if args.run_dir:
                if not args.partition or not args.method:
                    raise ValueError("--run-dir 需要 --partition 与 --method；不接受手填d_g/v_g/B_D")
                request_path = Path(args.output).with_name(Path(args.output).stem + "-request.json")
                prepared = prepare_constant_effect_request(args.run_dir, args.partition, args.method,
                    endpoint=args.endpoint, output=request_path)
                if prepared.get("status") != "prepared":
                    result = prepared
                    atomic_json(args.output, result)
                else:
                    result = run_constant_effect_request(prepared["request_path"], args.output)
            else:
                result = run_constant_effect_request(args.request, args.output)
        else:
            result = physical_run(load_config(args.config), args.output, args.molecule, args.resume)
        emit(result)
    except (ValueError, FileNotFoundError, ImportError, RuntimeError, ArithmeticError, KeyError, IndexError) as error:
        emit({"status": "failed", "error": type(error).__name__, "message": str(error)})
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()
