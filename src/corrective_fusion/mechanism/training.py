from __future__ import annotations

import importlib
import importlib.metadata
import json
import logging
import os
import random
import resource
import sys
import time
from pathlib import Path

import numpy as np

from .data import ROOT_SEED, seed_pair, training_jobs, write_json

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


torch = None

DEFAULT_MODEL = {
    "max_ell": 3, "max_L": 1, "num_interactions": 2, "correlation": 3,
    "r_max": 5.0, "num_radial_basis": 8, "num_cutoff_basis": 5,
    "radial_MLP": [64, 64, 64], "MLP_irreps": "16x0e",
    "interaction_first": "RealAgnosticInteractionBlock",
    "interaction": "RealAgnosticResidualInteractionBlock",
}
DEFAULT_TRAINING = {
    "batch_size": 5, "forces_weight": 1000.0, "lr": 0.01, "beta": 0.9,
    "weight_decay": 5e-7, "ema_decay": 0.99, "clip_grad": 10.0,
    "lr_factor": 0.8, "scheduler_patience": 50, "min_lr": 1e-6,
    "min_epochs": 500, "regular_cap": 3000, "extended_cap": 6000,
    "window_epochs": 100, "relative_improvement": 0.001, "num_threads": 2,
}


def stopping_status(losses, learning_rates, settings=DEFAULT_TRAINING):
    window = settings["window_epochs"]
    if len(losses) != len(learning_rates):
        raise ValueError("损失与学习率记录长度不一致")
    if len(losses) < max(settings["min_epochs"], 3 * window):
        return False
    if any(lr > settings["min_lr"] * (1 + 1e-8) for lr in learning_rates[-3 * window:]):
        return False
    means = np.asarray(losses[-3 * window:]).reshape(3, window).mean(axis=1)
    if not np.all(np.isfinite(means)) or np.any(means <= 0):
        return False
    return bool(np.all((means[:-1] - means[1:]) / means[:-1] < settings["relative_improvement"]))


def save_torch(path, state):
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, temporary)
    os.replace(temporary, path)


def versions():
    import torch as torch_module
    expected = {
        "mace-torch": "0.3.13", "torch": "2.5.1", "numpy": "1.26.4",
        "matscipy": "1.1.1", "e3nn": "0.4.4", "ase": "3.29.0",
    }
    actual = {name: importlib.metadata.version(name) for name in expected}
    for name, version in expected.items():
        if actual[name].split("+")[0] != version:
            raise RuntimeError(f"{name}: 需要 {version}，实际 {actual[name]}")
    return {**actual, "python": sys.version.split()[0], "cuda": torch_module.version.cuda}


class TrainingMetrics:
    path = os.devnull

    def __init__(self, **kwargs):
        pass

    def log(self, metrics):
        pass


class EpochLogger:
    def __init__(self, parent):
        self.parent = parent
        self.losses = []

    def log(self, metrics):
        if metrics.get("mode") == "opt":
            self.losses.append(float(metrics["loss"]))
        else:
            self.parent.log(metrics)


def train_loop(run_dir, settings, resume, mode, epoch_cap, export_only=False, **kwargs):
    upstream = importlib.import_module("mace.tools.train")
    from mace.tools.checkpoint import CheckpointState

    model, optimizer = kwargs["model"], kwargs["optimizer"]
    scheduler, ema = kwargs["lr_scheduler"], kwargs["ema"]
    loader, valid_loaders = kwargs["train_loader"], kwargs["valid_loaders"]
    device, checkpoint_handler = kwargs["device"], kwargs["checkpoint_handler"]
    scheduler.lr_scheduler.min_lrs = [settings["min_lr"]] * len(optimizer.param_groups)
    if kwargs["swa"] is not None or kwargs["distributed"] or ema is None:
        raise RuntimeError("正式训练仅支持固定损失、EMA、单设备配置")
    if len(valid_loaders) != 1 or not isinstance(loader.sampler, torch.utils.data.RandomSampler):
        raise RuntimeError("不支持当前数据装载器")
    if loader.sampler.generator is not loader.generator:
        raise RuntimeError("数据顺序必须使用独立于模型初始化的同一个随机发生器")
    loader.generator.manual_seed(settings["data_seed"])
    for valid in valid_loaders.values():
        valid.generator.manual_seed(settings["data_seed"])
    loss_history, rate_history = [], []
    best_loss, best_epoch, start_epoch, elapsed_before = float("inf"), None, 0, 0.0
    process_start = time.perf_counter()
    checkpoint_path = run_dir / "resume.pt"
    if resume:
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        for name, parameter in model.named_parameters():
            parameter.requires_grad_(state.get("requires_grad", {}).get(name, True))
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        ema.load_state_dict(state["ema"])
        ema.to(device=device)
        torch.set_rng_state(state["torch_rng"])
        np.random.set_state(state["numpy_rng"])
        random.setstate(state["python_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        loader.generator.set_state(state["train_generator"])
        for name, valid in valid_loaders.items():
            valid.generator.set_state(state["valid_generators"][name])
        loss_history, rate_history = state["losses"], state["learning_rates"]
        best_loss, best_epoch = state["best_loss"], state["best_epoch"]
        start_epoch, elapsed_before = state["epochs"], state["elapsed_seconds"]
    if export_only:
        if not resume or best_epoch is None:
            raise ValueError("仅导出需要已训练的有效最佳 checkpoint")
        minimum = settings["min_epochs"] if mode == "formal" else 1
        if not minimum <= best_epoch <= start_epoch or not np.isfinite(best_loss):
            raise ValueError("完整断点中的最佳 epoch/损失不满足冻结规则")
        completed_status = ("converged" if mode == "formal" and stopping_status(loss_history, rate_history, settings)
                            else f"{mode}_completed" if mode != "formal"
                            else "needs_extension" if epoch_cap < settings["extended_cap"] else "not_converged")
        progress = dict(state.get("progress", {}))
        progress.update(status=completed_status, mode=mode, epochs=start_epoch,
                        parameter_count=sum(p.numel() for p in model.parameters() if p.requires_grad),
                        train_count=len(loader.dataset), valid_count=sum(len(v.dataset) for v in valid_loaders.values()),
                        best_epoch=best_epoch, best_validation_loss=best_loss,
                        validation_loss=loss_history[-1], learning_rate_used=rate_history[-1],
                        learning_rate_next=max(g["lr"] for g in optimizer.param_groups),
                        train_steps=len(loader), elapsed_training_seconds=elapsed_before,
                        progress_recovered_from_checkpoint=True)
        write_json(run_dir / "progress.json", progress)
        return
    if start_epoch >= epoch_cap:
        raise ValueError("恢复上限必须大于已完成 epoch 数")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    if not resume:
        for name, valid in valid_loaders.items():
            loss, metrics = upstream.evaluate(
                model=model, loss_fn=kwargs["loss_fn"], data_loader=valid,
                output_args=kwargs["output_args"], device=device,
            )
            upstream.valid_err_log(loss, metrics, kwargs["logger"], kwargs["log_errors"], None, name)
    parameter_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    status = "running"
    minimum = settings["min_epochs"] if mode == "formal" else 1
    for epoch in range(start_epoch, epoch_cap):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        started = time.perf_counter()
        epoch_lr = max(group["lr"] for group in optimizer.param_groups)
        logger = EpochLogger(kwargs["logger"])
        upstream.train_one_epoch(
            model=model, loss_fn=kwargs["loss_fn"], data_loader=loader,
            optimizer=optimizer, epoch=epoch, output_args=kwargs["output_args"],
            max_grad_norm=kwargs["max_grad_norm"], ema=ema, logger=logger,
            device=device, distributed=False,
        )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        train_seconds = time.perf_counter() - started
        if not logger.losses or not np.all(np.isfinite(logger.losses)):
            raise FloatingPointError("训练损失出现非有限数")
        with ema.average_parameters():
            for name, valid in valid_loaders.items():
                loss, metrics = upstream.evaluate(
                    model=model, loss_fn=kwargs["loss_fn"], data_loader=valid,
                    output_args=kwargs["output_args"], device=device,
                )
                upstream.valid_err_log(loss, metrics, kwargs["logger"], kwargs["log_errors"], epoch, name)
            loss = float(loss)
            if not np.isfinite(loss):
                raise FloatingPointError("验证损失出现非有限数")
            if epoch + 1 >= minimum and loss < best_loss:
                best_loss, best_epoch = loss, epoch + 1
                checkpoint_handler.save(CheckpointState(model, optimizer, scheduler), epochs=epoch)
        validation_seconds = time.perf_counter() - started - train_seconds
        loss_history.append(loss)
        rate_history.append(epoch_lr)
        scheduler.step(metrics=loss)
        converged = mode == "formal" and stopping_status(loss_history, rate_history, settings)
        if mode != "formal" and epoch + 1 == epoch_cap:
            status = f"{mode}_completed"
        elif converged:
            status = "converged"
        elif epoch + 1 == epoch_cap:
            status = "needs_extension" if epoch_cap < settings["extended_cap"] else "not_converged"
        elapsed = elapsed_before + time.perf_counter() - process_start
        state = {
            "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "requires_grad": {name: p.requires_grad for name, p in model.named_parameters()},
            "scheduler": scheduler.state_dict(), "ema": ema.state_dict(),
            "torch_rng": torch.get_rng_state(), "numpy_rng": np.random.get_state(),
            "python_rng": random.getstate(),
            "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
            "train_generator": loader.generator.get_state(),
            "valid_generators": {name: v.generator.get_state() for name, v in valid_loaders.items()},
            "epochs": epoch + 1, "losses": loss_history, "learning_rates": rate_history,
            "best_loss": best_loss, "best_epoch": best_epoch, "elapsed_seconds": elapsed,
        }
        progress = {
            "status": status, "mode": mode, "epochs": epoch + 1,
            "parameter_count": parameter_count, "train_count": len(loader.dataset),
            "valid_count": sum(len(v.dataset) for v in valid_loaders.values()),
            "best_epoch": best_epoch, "best_validation_loss": None if best_epoch is None else best_loss,
            "validation_loss": loss, "training_loss_mean": float(np.mean(logger.losses)),
            "learning_rate_used": epoch_lr, "learning_rate_next": max(g["lr"] for g in optimizer.param_groups),
            "train_seconds": train_seconds, "validation_seconds": validation_seconds,
            "train_steps": len(loader), "seconds_per_train_step": train_seconds / len(loader),
            "elapsed_training_seconds": elapsed,
            "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
            "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None,
            "cpu_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024),
        }
        state["progress"] = progress
        save_torch(checkpoint_path, state)
        write_json(run_dir / "progress.json", progress)
        logging.info("[OK] epoch=%d status=%s lr=%.7g step=%.5fs", epoch + 1, status, epoch_lr, train_seconds / len(loader))
        if status != "running":
            break


def train(config: dict, run_dir, resume=False):

    global torch
    import torch as torch_module

    torch = torch_module
    started = time.perf_counter()
    actual_versions = versions()
    cfg = dict(config)
    molecule, width = cfg["molecule"].lower(), int(cfg["width"])
    root_seed = int(cfg.get("root_seed", ROOT_SEED))
    role, replica = cfg.get("role", "fit"), int(cfg.get("replica", 0))
    smoke = bool(cfg.get("smoke", False))
    mode = "smoke" if smoke else "formal"
    if molecule == "ethanol":
        if role != "development" or not 0 <= replica < 4 or width not in (32, 48, 64, 96, 128):
            raise ValueError("ethanol 仅允许五宽度、四副本开发任务")
        init_seed = [1103, 2207, 3301, 4409][replica]
        data_seed = int(np.random.SeedSequence([root_seed, 0, replica, 1]).generate_state(1)[0])
    else:
        jobs = training_jobs(molecule, bool(cfg.get("conditional_aspirin", False)), root_seed=root_seed)
        if not any(j["role"] == role and j["replica"] == replica and j["width"] == width for j in jobs):
            raise ValueError("任务不属于正式训练表或条件补组未启用")
        init_seed, data_seed = seed_pair(molecule, role, replica, root_seed)
    dtype = cfg.get("dtype", "float64")
    if dtype != "float64" and not smoke:
        raise ValueError("正式训练精度冻结为 float64；float32 训练须先完成另行精度桥接")
    if dtype not in ("float32", "float64"):
        raise ValueError("未知训练精度")
    device = cfg.get("device", "cuda")
    if device not in ("cpu", "cuda"):
        raise ValueError("固定版本训练仅支持 cpu/cuda")
    settings = dict(DEFAULT_TRAINING)
    settings.update(num_threads=int(cfg.get("num_threads", 2)), data_seed=data_seed)
    cap = int(cfg.get("epochs", 2 if smoke else (6000 if cfg.get("extend") else 3000)))
    if smoke and cap not in (1, 2):
        raise ValueError("smoke 仅允许 1 或 2 epoch")
    if not smoke and cap not in (3000, 6000):
        raise ValueError("正式上限只允许 3000 或 6000 epoch")
    run_dir, data_dir = Path(run_dir).resolve(), Path(cfg["data_dir"]).resolve()
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest["molecule"].lower() != molecule:
        raise ValueError("训练数据与请求分子不一致")
    if manifest.get("split_seed", ROOT_SEED) != root_seed:
        raise ValueError("训练配置种子与预处理数据划分不一致")
    expected_train = 450 if molecule == "3bpa" else 950
    if not smoke and (manifest["sizes"]["train"], manifest["sizes"]["valid"]) != (expected_train, 50):
        raise ValueError("正式训练/验证样本量不符")
    settings["energy_weight"] = float(manifest["atoms"] ** 2)
    if run_dir.exists() and any(run_dir.iterdir()) and not resume:
        raise FileExistsError("运行目录非空；恢复须显式 resume=True")
    run_dir.mkdir(parents=True, exist_ok=True)
    name = f"{mode}-{molecule}-{role}{replica:02d}-c{width}-{dtype}"
    for directory in ("models", "checkpoints"):
        (run_dir / directory).mkdir(exist_ok=True)
    request = dict(molecule=molecule, width=width, role=role, replica=replica, root_seed=root_seed,
                   init_seed=init_seed, data_seed=data_seed, dtype=dtype, device=device,
                   mode=mode, versions=actual_versions, model=DEFAULT_MODEL, training=settings,
                   data_dir=str(data_dir), data=manifest, tf32=False, amp=False,
                   checkpoint_selection="正式 epoch≥500 的最小优化验证 EMA 损失；smoke 从 epoch 1 起")
    request["input_files"] = {
        part: {"bytes": (data_dir / f"{part}.extxyz").stat().st_size,
               "mtime_ns": (data_dir / f"{part}.extxyz").stat().st_mtime_ns}
        for part in ("train", "valid")
    }
    request_path = run_dir / "request.json"
    export_only = False
    if resume:
        if json.loads(request_path.read_text(encoding="utf-8")) != request:
            raise ValueError("恢复的科学配置、环境或数据已变化")
        if not (run_dir / "resume.pt").is_file():
            raise FileNotFoundError("没有可恢复的完整 checkpoint")
        state = torch.load(run_dir / "resume.pt", map_location="cpu", weights_only=False)
        export_only = state["epochs"] >= cap or (
            mode == "formal" and stopping_status(state["losses"], state["learning_rates"], settings))
        if export_only and (run_dir / "result.json").exists():
            completed = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
            if completed["epochs"] == state["epochs"] and Path(completed["model_path"]).is_file():
                return completed
    else:
        write_json(request_path, request)
    torch.set_num_threads(settings["num_threads"])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    files = {part: data_dir / f"{part}.extxyz" for part in ("train", "valid")}
    if smoke:
        for part, source in list(files.items()):
            target = run_dir / f"{part}.extxyz"
            lines = source.read_text(encoding="utf-8").splitlines(keepends=True)
            target.write_text("".join(lines[:10 * (manifest["atoms"] + 2)]), encoding="utf-8")
            files[part] = target
    options = dict(name=name, seed=init_seed, device=device, default_dtype=dtype,
                   model="ScaleShiftMACE", train_file=str(files["train"]), valid_file=str(files["valid"]),
                   energy_key="REF_energy", forces_key="REF_forces",
                   E0s="{" + ",".join(f"{z}:0.0" for z in sorted(set(manifest["atomic_numbers"]))) + "}",
                   mean=0.0, std=manifest["training_force_rms_ev_per_angstrom"],
                   num_channels=width, loss="weighted", energy_weight=settings["energy_weight"],
                   forces_weight=1000.0, optimizer="adam", lr=settings["lr"], beta=settings["beta"],
                   weight_decay=settings["weight_decay"], ema_decay=settings["ema_decay"],
                   lr_factor=settings["lr_factor"], scheduler_patience=settings["scheduler_patience"],
                   clip_grad=settings["clip_grad"], batch_size=5, valid_batch_size=5, num_workers=0,
                   max_num_epochs=cap, eval_interval=1, error_table="TotalRMSE", plot="False", enable_cueq="False",
                   checkpoints_dir=str(run_dir / "checkpoints"), model_dir=str(run_dir / "models"))
    options.update(DEFAULT_MODEL)
    options["radial_MLP"] = str(DEFAULT_MODEL["radial_MLP"])
    from mace import tools
    from mace.cli import run_train

    parsed = tools.build_default_arg_parser().parse_args([f"--{key}={value}" for key, value in options.items()]
                                                        + ["--ema", "--amsgrad", "--save_cpu"])
    original_train, original_configure = tools.train, run_train.configure_model
    original_setup_logger, original_metrics = tools.setup_logger, tools.MetricsLogger

    def coupled_model(*args, **kwargs):
        target_dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch.float64)
        torch.manual_seed(init_seed)
        try:
            model, output_args = original_configure(*args, **kwargs)
        finally:
            torch.set_default_dtype(target_dtype)
        return model.to(dtype=target_dtype), output_args

    run_train.configure_model = coupled_model
    tools.train = lambda **kwargs: train_loop(run_dir, settings, resume, mode, cap, export_only, **kwargs)
    tools.setup_logger = lambda **kwargs: original_setup_logger(**{**kwargs, "directory": None})
    tools.MetricsLogger = TrainingMetrics
    previous_cwd = Path.cwd()
    attempt_status = "failed"
    try:
        os.chdir(run_dir)
        random.seed(init_seed)
        run_train.run(parsed)
        progress = json.loads((run_dir / "progress.json").read_text(encoding="utf-8"))
        progress.update(model_path=str(run_dir / "models" / f"{name}.model"),
                        process_seconds=time.perf_counter() - started,
                        mature_replica=progress["status"] == "converged" and not smoke,
                        molecule=molecule, role=role, replica=replica, width=width,
                        init_seed=init_seed, data_seed=data_seed)
        write_json(run_dir / "result.json", progress)
        attempt_status = progress["status"]
        return progress
    except Exception as error:
        write_json(run_dir / "failure.json", dict(type=type(error).__name__, message=str(error),
                                                  process_seconds=time.perf_counter() - started))
        raise
    finally:
        tools.train, run_train.configure_model = original_train, original_configure
        tools.setup_logger, tools.MetricsLogger = original_setup_logger, original_metrics
        os.chdir(previous_cwd)
        with (run_dir / "attempts.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(dict(status=attempt_status, resume=bool(resume), epoch_cap=cap,
                                          process_seconds=time.perf_counter() - started,
                                          device=device, threads=settings["num_threads"]),
                                    ensure_ascii=False, allow_nan=False) + "\n")


def predict_energies(model, numbers, coordinates, device="cpu", batch_size=32):
    import torch
    from ase import Atoms
    from mace import data
    from mace.tools import AtomicNumberTable
    from mace.tools.torch_geometric.dataloader import DataLoader

    z_table = AtomicNumberTable([int(z) for z in model.atomic_numbers])
    heads = getattr(model, "heads", ["Default"])
    values = []
    with torch.no_grad():
        for start in range(0, len(coordinates), batch_size):
            graphs = [data.AtomicData.from_config(
                data.config_from_atoms(Atoms(numbers=numbers, positions=xyz, pbc=False)),
                z_table=z_table, cutoff=float(model.r_max), heads=heads)
                for xyz in coordinates[start:start + batch_size]]
            batch = next(iter(DataLoader(graphs, batch_size=len(graphs), shuffle=False))).to(device)
            result = model(batch.to_dict(), training=False, compute_force=False, compute_stress=False)
            values.append(result["energy"].detach().cpu().double().numpy())
    result = np.concatenate(values)
    if result.shape != (len(coordinates),) or not np.isfinite(result).all():
        raise ValueError("逐点预测缺失或非有限")
    return result


def predict(run_dir, data_dir=None, device="cpu", batch_size=32, allow_smoke=False):
    global torch
    import torch as torch_module

    torch = torch_module
    versions()
    run_dir = Path(run_dir).resolve()
    request = json.loads((run_dir / "request.json").read_text(encoding="utf-8"))
    result = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
    if not result["mature_replica"] and not (allow_smoke and result["mode"] == "smoke"):
        raise ValueError("非收敛模型不能作为成熟容量副本；smoke 仅可显式用于工程验证")
    data_dir = Path(data_dir or request["data_dir"]).resolve()
    if json.loads((data_dir / "manifest.json").read_text(encoding="utf-8")) != request["data"]:
        raise ValueError("预测输入与训练绑定数据不一致")
    output_path = run_dir / "predictions.npz"
    if output_path.exists():
        raise FileExistsError("逐点预测已存在；未改输入应复用")
    started = time.perf_counter()
    outputs, timing = {}, {}
    with np.load(data_dir / "pools.npz", allow_pickle=False) as pools:
        for dtype_name in ("float32", "float64"):
            dtype = getattr(torch, dtype_name)
            torch.set_default_dtype(dtype)
            model = torch.load(result["model_path"], map_location="cpu", weights_only=False).to(device=device, dtype=dtype)
            model.eval()
            for parameter in model.parameters():
                parameter.requires_grad_(False)
            for part in ("main", "outer"):
                begin = time.perf_counter()
                outputs[f"{part}_{dtype_name}_energy_ev"] = predict_energies(
                    model, pools["numbers"], pools[f"{part}_coords"], device, batch_size)
                timing[f"{part}_{dtype_name}"] = time.perf_counter() - begin
            del model
        for part in ("main", "outer"):
            outputs[f"{part}_frame_ids"] = pools[f"{part}_frame_ids"]
    temporary = output_path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, **outputs)
    os.replace(temporary, output_path)
    info = dict(status="complete", energy_unit="eV", full_pool=True,
                mature_replica=result["mature_replica"], timings=timing,
                total_seconds=time.perf_counter() - started, role=request["role"],
                model_path=result["model_path"], data_dir=str(data_dir),
                training_precision_recovered_by_cast=False)
    write_json(run_dir / "prediction.json", info)
    return info


def assemble_outputs(run_dirs, data_dir, output_path, role, *, allow_smoke=False):

    if role not in ("ref", "fit", "test", "development"):
        raise ValueError("未知训练角色")
    manifest = json.loads((Path(data_dir) / "manifest.json").read_text(encoding="utf-8"))
    records = {}
    for run_dir in map(Path, run_dirs):
        request = json.loads((run_dir / "request.json").read_text(encoding="utf-8"))
        result = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
        if request["role"] != role or request["data"] != manifest:
            raise ValueError("组装混入不同数据或训练角色")
        if not result["mature_replica"] and not (allow_smoke and result["mode"] == "smoke"):
            raise ValueError("非成熟模型禁止进入正式张量")
        key = (request["replica"], request["width"])
        if key in records:
            raise ValueError("重复副本/宽度")
        records[key] = (run_dir, request, result)
    replicas = sorted({replica for replica, _ in records})
    widths = sorted({width for _, width in records})
    if not records or len(records) != len(replicas) * len(widths):
        raise ValueError("缺少配对训练副本；条件补组须单独组装")
    payload = dict(widths=np.asarray(widths), replica_ids=np.asarray(replicas), role=np.array(role),
                   split_seed=np.array(manifest["split_seed"]),
                   molecule=np.array(manifest["molecule"]),
                   training_energy_variance_ev2=np.array(manifest["training_energy_variance_ev2"]),
                   training_energy_origin_ev=np.array(manifest["training_energy_origin_ev"]),
                   energy_unit=np.array("eV"), mature_replicas=np.array(not allow_smoke))
    counts, seeds = [], []
    for width in widths:
        count = {records[(r, width)][2]["parameter_count"] for r in replicas}
        if len(count) != 1:
            raise ValueError("同宽度实例参数量不一致")
        counts.append(count.pop())
    for replica in replicas:
        identity = {(records[(replica, width)][1]["init_seed"], records[(replica, width)][1]["data_seed"])
                    for width in widths}
        if len(identity) != 1:
            raise ValueError("同副本不同宽度没有共享初始化/数据流")
        seeds.append(identity.pop())
    if len(set(seed for pair in seeds for seed in pair)) != 2 * len(seeds):
        raise ValueError("不同训练副本随机流发生碰撞")
    payload.update(param_counts=np.asarray(counts), seeds=np.asarray(seeds, dtype=np.uint64))
    for part in ("main", "outer"):
        values = []
        expected_ids = None
        for replica in replicas:
            row = []
            for width in widths:
                with np.load(records[(replica, width)][0] / "predictions.npz", allow_pickle=False) as prediction:
                    ids = prediction[f"{part}_frame_ids"]
                    if expected_ids is not None and not np.array_equal(expected_ids, ids):
                        raise ValueError("逐点预测的池顺序不一致")
                    expected_ids = ids.copy()
                    row.append(prediction[f"{part}_float64_energy_ev"].copy())
            values.append(row)
        payload[f"{part}_energies"] = np.asarray(values, dtype=np.float64)
        payload[f"{part}_frame_ids"] = expected_ids
    output_path = Path(output_path)
    if output_path.exists():
        raise FileExistsError("角色张量已存在，不能覆盖冻结输入")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, **payload)
    return {"path": str(output_path), "shape": list(payload["main_energies"].shape), "role": role}
