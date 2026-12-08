from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
import glob
import json
import os
from pathlib import Path
import resource
import shutil
import subprocess
import sys
import threading
import time
import uuid

import numpy as np

if __package__:
    from .psi4 import (
        ANGSTROM_PER_BOHR,
        HARTREE_TO_KCAL_MOL,
        HFCalculationError,
        HFEnvironmentError,
        _write,
        classify_failure,
        ensure_single_dft_engine,
    )
else:
    HARTREE_TO_KCAL_MOL = 627.5094740631
    ANGSTROM_PER_BOHR = .529177210903

    def _write(path, value):
        path = Path(path)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        os.replace(temporary, path)

    def classify_failure(error_type, message, *, phase="scf"):
        if phase != "scf":
            return "fatal_environment"
        if error_type in {"SCFConvergenceError", "ConvergenceError", "ConvergenceFailure",
                          "FloatingPointError", "LinAlgError", "TimeoutExpired"}:
            return "retryable_scf"
        if error_type in {"ImportError", "ModuleNotFoundError", "FileNotFoundError", "PermissionError",
                          "ValidationError", "InputError", "BasisSetNotFound", "KeyError", "ValueError"}:
            return "fatal_environment"
        text = str(message).lower()
        environment_signals = ("no module named", "cannot import", "basis set not found", "unknown option",
                               "not a valid option", "not available", "not installed", "memory allocation",
                               "permission denied", "could not find", "unrecognized functional", "cuda driver")
        if any(signal in text for signal in environment_signals):
            return "fatal_environment"
        numerical_signals = ("could not converge scf", "scf failed to converge", "scf convergence",
                             "scf not converged", "scf iterations", "diis", "cholesky decomposition",
                             "matrix power", "linear dependence", "non-finite energy")
        return "retryable_scf" if any(signal in text for signal in numerical_signals) else "fatal_worker"


GPU4PYSCF_RETRY_OPTIONS = (
    {"init_guess": "minao", "max_cycle": 100, "damp": 0.0, "soscf": False},
    {"init_guess": "atom", "max_cycle": 100, "damp": 0.0, "soscf": False},
    {"init_guess": "atom", "max_cycle": 300, "damp": 0.0, "soscf": False},
    {"init_guess": "atom", "max_cycle": 500, "damp": 0.2, "soscf": True},
)


@dataclass(frozen=True)
class GPU4PySCFConfig:
    python: str
    workers: int = 8
    threads: int = 1
    memory_gib: int = 8
    timeout_seconds: float = 7200.
    version: str = "2.15.1"
    gpu4pyscf_version: str | None = None
    auxbasis: str = "def2-universal-jkfit"
    tight: bool = False

    @classmethod
    def from_dict(cls, mapping):
        allowed = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in dict(mapping).items() if k in allowed})


def gpu4pyscf_contract(symbols, xyz, attempt=0, tight=False, auxbasis="def2-universal-jkfit"):
    if attempt not in range(len(GPU4PYSCF_RETRY_OPTIONS)):
        raise ValueError("SCF 重试超出冻结顺序")
    xyz = np.asarray(xyz, dtype=np.float64)
    if xyz.shape != (len(symbols), 3) or not np.isfinite(xyz).all():
        raise ValueError("非法 HF 几何")
    return {
        "schema_name": "gpu4pyscf_input",
        "schema_version": 1,
        "symbols": list(symbols),
        "geometry_bohr": (xyz / ANGSTROM_PER_BOHR).reshape(-1).tolist(),
        "charge": 0,
        "spin": 0,
        "symmetry": False,
        "method": "wb97m-d3bj",
        "basis": "def2-tzvppd",
        "auxbasis": str(auxbasis),
        "grid": [175, 974] if tight else [99, 590],
        "prune": None,
        "nlc": "",
        "conv_tol": 1e-11 if tight else 1e-9,
        **GPU4PYSCF_RETRY_OPTIONS[attempt],
    }


def _cuda_env(python_executable, threads):
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(threads)
    env["OPENBLAS_NUM_THREADS"] = str(threads)
    env["MKL_NUM_THREADS"] = str(threads)
    env_root = Path(python_executable).resolve().parent.parent
    nv_libs = [p for p in glob.glob(str(env_root / "lib" / "python*" / "site-packages" / "nvidia" / "*" / "lib"))
               if os.path.isdir(p)]
    cuda_homes = sorted(glob.glob("/usr/local/cuda*"))
    cuda_path = "/usr/local/cuda" if os.path.isdir("/usr/local/cuda") else (cuda_homes[-1] if cuda_homes else "")
    if cuda_path:
        env.setdefault("CUDA_PATH", cuda_path)
        inc = f"{cuda_path}/targets/x86_64-linux/include"
        if os.path.isdir(inc):
            env["CPATH"] = inc + (":" + env["CPATH"] if env.get("CPATH") else "")
        lib64 = f"{cuda_path}/lib64"
        if os.path.isdir(lib64):
            nv_libs.append(lib64)
    if nv_libs:
        existing = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = ":".join(nv_libs + ([existing] if existing else []))
    if os.path.isdir("/tmp/nvidia-mps"):
        env.setdefault("CUDA_MPS_PIPE_DIRECTORY", "/tmp/nvidia-mps")
        env.setdefault("CUDA_MPS_LOG_DIRECTORY", "/tmp/nvidia-mps")
    return env


def _command(python, mode, input_path, output_path, config):
    cmd = [
        python, "-c", "import runpy,sys; runpy.run_path(sys.argv.pop(1), run_name='__main__')",
        str(Path(__file__).resolve()), mode, str(input_path), "--output", str(output_path),
        "--threads", str(config.threads), "--memory-gib", str(config.memory_gib),
        "--version", config.version,
    ]
    if config.gpu4pyscf_version:
        cmd.extend(["--gpu4pyscf-version", str(config.gpu4pyscf_version)])
    return cmd


def _finalize_query_result(folder, query_id, attempts):
    success = bool(attempts and attempts[-1]["status"] == "completed")
    if not attempts:
        return {"query_id": query_id, "status": "not_started", "energy_kcal_mol": None,
                "attempts": [], "hf_calls": 0, "scf_calls": 0, "retries": 0,
                "wall_seconds": 0.0, "cpu_seconds": 0.0, "reused": False,
                "failure_kind": "fatal_environment", "reason": "earlier_worker_fatal"}
    result = {"query_id": query_id, "status": "completed" if success else "failed",
              "energy_kcal_mol": attempts[-1].get("energy_kcal_mol") if success else None,
              "attempts": attempts, "hf_calls": len(attempts), "retries": max(0, len(attempts) - 1),
              "scf_calls": sum(bool(event.get("scf_started", event["status"] == "completed")) for event in attempts),
              "failure_kind": None if success else (attempts[-1].get("failure_kind", "fatal_environment") if attempts else "fatal_environment"),
              "wall_seconds": sum(e["wall_seconds"] for e in attempts),
              "cpu_seconds": sum(e.get("cpu_seconds", 0.) for e in attempts), "reused": False}
    _write(Path(folder) / "result.json", result)
    return result


class GPU4PySCFEnergy:
    def __init__(self, domain, config, output_dir, *, preflight_backend=None, worker_backend=None):
        self.domain = domain
        self.config = config if isinstance(config, GPU4PySCFConfig) else GPU4PySCFConfig.from_dict(config)
        if min(self.config.workers, self.config.threads, self.config.memory_gib, self.config.timeout_seconds) <= 0:
            raise ValueError("DFT 并发、线程、内存和超时必须为正")
        self.output_dir = Path(output_dir).resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.backend_identity = ensure_single_dft_engine(self.output_dir, backend="gpu4pyscf", tight=self.config.tight)
        self.last_report, self.events, self._serial = None, [], 0
        self._fatal = threading.Event()
        self._preflight_backend = preflight_backend
        self._worker_backend = worker_backend
        self.preflight_report = self.preflight()

    def preflight(self):
        contracts = [
            gpu4pyscf_contract(self.domain.symbols, self.domain.reference, attempt,
                               self.config.tight, self.config.auxbasis)
            for attempt in range(len(GPU4PYSCF_RETRY_OPTIONS))
        ]
        root = self.output_dir / "preflight"
        root.mkdir(exist_ok=True)
        folder = root / f"attempt-{len(list(root.glob('attempt-*'))):04d}"
        folder.mkdir()
        request = {"configuration": asdict(self.config), "contracts": contracts}
        _write(folder / "input.json", request)
        started = time.perf_counter()
        report = {"success": False, "failure_kind": "fatal_environment", "HF_calls": 0}
        try:
            if self._preflight_backend is not None:
                report = dict(self._preflight_backend(self.config, contracts, folder))
                report["preflight_backend"] = "explicitly_injected"
            else:
                interpreter = (shutil.which(self.config.python) if os.path.sep not in self.config.python
                               else str(Path(self.config.python).expanduser().resolve()))
                if not interpreter or not Path(interpreter).is_file() or not os.access(interpreter, os.X_OK):
                    raise FileNotFoundError(f"GPU4PySCF 解释器不可执行：{self.config.python}")
                output = folder / "output.json"
                result = subprocess.run(
                    _command(interpreter, "--preflight", folder / "input.json", output, self.config),
                    cwd=folder, env=_cuda_env(interpreter, self.config.threads),
                    stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT,
                    timeout=min(120.0, self.config.timeout_seconds), check=False,
                )
                report = json.loads(output.read_text(encoding="utf-8")) if output.exists() else {
                    "success": False, "failure_kind": "fatal_environment", "HF_calls": 0,
                    "error": f"GPU4PySCF 预检进程退出 {result.returncode}，未返回结构化结果",
                }
                report["returncode"] = result.returncode
                if result.returncode != 0:
                    report["success"] = False
            if report.get("success"):
                if report.get("pyscf_version") != self.config.version or report.get("HF_calls") != 0:
                    raise ValueError("预检版本或零SCF调用合同不符")
                if self.config.gpu4pyscf_version and report.get("gpu4pyscf_version") != self.config.gpu4pyscf_version:
                    raise ValueError("预检 GPU4PySCF 版本不符")
        except Exception as error:
            report.update(success=False, failure_kind="fatal_environment", error=f"{type(error).__name__}: {error}")
        report.update(wall_seconds=time.perf_counter() - started, directory=str(folder),
                      configuration=asdict(self.config), backend="gpu4pyscf")
        _write(folder / "report.json", report)
        _write(self.output_dir / "preflight.json", report)
        if not report.get("success"):
            self._fatal.set()
            self.last_report = {"queries": [], "hf_calls": 0, "executed_calls": 0, "failed_queries": 0,
                                "fatal_environment": True, "preflight": report,
                                "batch_wall_seconds": report["wall_seconds"]}
            raise HFEnvironmentError(self.last_report)
        return report

    def _prepare_query(self, xyz, query_id):
        if not query_id or query_id in (".", "..") or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_." for c in query_id):
            raise ValueError("query_id 必须是稳定的简单文件名")
        folder = self.output_dir / query_id
        folder.mkdir(exist_ok=True)
        contracts = [
            gpu4pyscf_contract(self.domain.symbols, xyz, attempt, self.config.tight, self.config.auxbasis)
            for attempt in range(len(GPU4PYSCF_RETRY_OPTIONS))
        ]
        request = {"xyz_angstrom": xyz.tolist(), "symbols": self.domain.symbols,
                   "configuration": asdict(self.config), "query_id": query_id,
                   "backend": "gpu4pyscf", "hf_contract": contracts}
        request_path, result_path = folder / "request.json", folder / "result.json"
        if request_path.exists():
            if json.loads(request_path.read_text(encoding="utf-8")) != request:
                raise ValueError(f"恢复输入改变: {query_id}")
        else:
            _write(request_path, request)
        if result_path.exists():
            previous = json.loads(result_path.read_text(encoding="utf-8"))
            if str(previous.get("failure_kind", "")).startswith("fatal"):
                self._fatal.set()
            return {**previous, "reused": True}, None
        return None, {"query_id": query_id, "folder": str(folder), "contracts": contracts}

    def _run_injected_shard(self, shard_tasks):
        results = {}
        for task in shard_tasks:
            query_id = task["query_id"]
            folder = Path(task["folder"])
            if self._fatal.is_set():
                results[query_id] = _finalize_query_result(folder, query_id, [])
                continue
            attempts = []
            for number, payload in enumerate(task["contracts"]):
                if self._fatal.is_set():
                    break
                attempt_dir = folder / f"attempt-{number}"
                attempt_dir.mkdir(exist_ok=True)
                event_path = attempt_dir / "event.json"
                input_path, output_path = attempt_dir / "input.json", attempt_dir / "output.json"
                if event_path.exists():
                    event = json.loads(event_path.read_text(encoding="utf-8"))
                    if event.get("status") == "completed":
                        attempts.append(event)
                        break
                    if event.get("status") == "failed":
                        attempts.append(event)
                        if str(event.get("failure_kind", "")).startswith("fatal"):
                            self._fatal.set()
                            break
                        continue
                    raise RuntimeError(f"HF 尝试状态不明，检查工作目录后恢复: {attempt_dir}")
                if input_path.exists() and json.loads(input_path.read_text(encoding="utf-8")) != payload:
                    raise ValueError("恢复时 HF 单点输入变化")
                _write(input_path, payload)
                event = {"query_id": query_id, "attempt": number, "status": "running",
                         "backend": "gpu4pyscf", "threads": self.config.threads,
                         "memory_gib": self.config.memory_gib}
                _write(event_path, event)
                start = time.perf_counter()
                try:
                    raw = dict(self._worker_backend(self.config, payload, number, attempt_dir))
                    _write(output_path, raw)
                    event.update({k: raw[k] for k in ("cpu_seconds", "peak_rss_bytes", "compute_seconds", "error", "failure_kind", "scf_started") if k in raw})
                    if raw.get("success"):
                        energy = float(raw["energy_hartree"])
                        if not np.isfinite(energy):
                            raise FloatingPointError("DFT 能量非有限")
                        event.update(status="completed", energy_kcal_mol=energy * HARTREE_TO_KCAL_MOL)
                    else:
                        kind = raw.get("failure_kind", "fatal_worker")
                        event.update(status="failed", error=raw.get("error", "GPU4PySCF worker failed"), failure_kind=kind)
                        if str(kind).startswith("fatal"):
                            self._fatal.set()
                except Exception as error:
                    kind = classify_failure(type(error).__name__, str(error), phase="scf")
                    event.update(status="failed", failure_kind=kind, error=f"{type(error).__name__}: {error}")
                    if kind.startswith("fatal"):
                        self._fatal.set()
                finally:
                    event["wall_seconds"] = time.perf_counter() - start
                    _write(event_path, event)
                attempts.append(event)
                if event["status"] == "completed" or str(event.get("failure_kind", "")).startswith("fatal"):
                    break
            results[query_id] = _finalize_query_result(folder, query_id, attempts)
        return results

    def _run_subprocess_shard(self, shard_tasks):
        if self._fatal.is_set():
            return {t["query_id"]: _finalize_query_result(t["folder"], t["query_id"], []) for t in shard_tasks}
        shard_root = self.output_dir / ".shards"
        shard_root.mkdir(exist_ok=True)
        tag = uuid.uuid4().hex
        in_path = shard_root / f"shard-{tag}-in.json"
        out_path = shard_root / f"shard-{tag}-out.json"
        _write(in_path, {"configuration": asdict(self.config), "tasks": shard_tasks})
        interpreter = (shutil.which(self.config.python) if os.path.sep not in self.config.python
                       else str(Path(self.config.python).expanduser().resolve()))
        timeout_total = self.config.timeout_seconds * max(1, len(shard_tasks))
        proc_error = None
        try:
            proc = subprocess.run(
                _command(interpreter, "--shard-worker", in_path, out_path, self.config),
                cwd=shard_root, env=_cuda_env(interpreter, self.config.threads),
                stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT,
                timeout=timeout_total, check=False,
            )
            if proc.returncode != 0 and not out_path.exists():
                proc_error = f"GPU4PySCF shard worker exited {proc.returncode}"
        except subprocess.TimeoutExpired:
            proc_error = "GPU4PySCF 分片子进程超时"
        except (OSError, ValueError) as error:
            proc_error = f"{type(error).__name__}: {error}"
            self._fatal.set()

        shard_summary = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
        if shard_summary.get("fatal_environment"):
            self._fatal.set()

        results = {}
        for task in shard_tasks:
            query_id = task["query_id"]
            folder = Path(task["folder"])
            result_path = folder / "result.json"
            if result_path.exists():
                row = json.loads(result_path.read_text(encoding="utf-8"))
                if str(row.get("failure_kind", "")).startswith("fatal"):
                    self._fatal.set()
                results[query_id] = {**row, "reused": False}
            else:
                kind = "fatal_environment" if self._fatal.is_set() else "fatal_worker"
                if kind.startswith("fatal"):
                    self._fatal.set()
                results[query_id] = {
                    "query_id": query_id, "status": "not_started" if self._fatal.is_set() else "failed",
                    "energy_kcal_mol": None, "attempts": [], "hf_calls": 0, "scf_calls": 0, "retries": 0,
                    "wall_seconds": 0.0, "cpu_seconds": 0.0, "reused": False,
                    "failure_kind": kind, "error": proc_error or shard_summary.get("error", "shard_incomplete"),
                }
        return results

    def evaluate_with_cost(self, xyz, query_ids=None):
        if self._fatal.is_set():
            raise HFEnvironmentError(self.last_report or {"queries": [], "hf_calls": 0, "executed_calls": 0,
                                                          "fatal_environment": True, "preflight": self.preflight_report})
        xyz = np.asarray(xyz, dtype=np.float64).reshape(-1, self.domain.n_atoms, 3)
        if not self.domain.valid_cartesian(xyz).all():
            raise ValueError("非法几何不调用 HF；域外零目标须由采样器处理")
        if query_ids is None:
            query_ids = [f"query-{self._serial+i:09d}" for i in range(len(xyz))]
            self._serial += len(xyz)
        if len(query_ids) != len(xyz) or len(set(query_ids)) != len(query_ids):
            raise ValueError("每个 HF 样本需要唯一 query_id")
        start = time.perf_counter()
        resolved = {}
        pending = []
        for coord, qid in zip(xyz, query_ids):
            cached, task = self._prepare_query(coord, qid)
            if cached is not None:
                resolved[qid] = cached
            else:
                pending.append(task)
        if pending and not self._fatal.is_set():
            n_shards = min(self.config.workers, len(pending))
            shards = [pending[i::n_shards] for i in range(n_shards)]
            runner = self._run_injected_shard if self._worker_backend is not None else self._run_subprocess_shard
            if n_shards == 1:
                resolved.update(runner(shards[0]))
            else:
                with ThreadPoolExecutor(max_workers=n_shards) as pool:
                    for shard_out in pool.map(runner, shards):
                        resolved.update(shard_out)
        elif pending:
            for task in pending:
                resolved[task["query_id"]] = _finalize_query_result(task["folder"], task["query_id"], [])

        results = [resolved[qid] for qid in query_ids]
        self.events.extend(event for row in results if not row["reused"] for event in row["attempts"])
        report = {"queries": results, "hf_calls": sum(r["hf_calls"] for r in results),
                  "executed_calls": sum(r["hf_calls"] for r in results if not r["reused"]),
                  "failed_queries": sum(r["status"] != "completed" for r in results),
                  "cold_process_seconds": sum(r["wall_seconds"] for r in results),
                  "batch_wall_seconds": time.perf_counter() - start,
                  "cpu_seconds": sum(r["cpu_seconds"] for r in results),
                  "scf_calls": sum(r.get("scf_calls", r["hf_calls"]) for r in results),
                  "not_started_queries": sum(r["status"] == "not_started" for r in results),
                  "fatal_environment": self._fatal.is_set(), "preflight": self.preflight_report,
                  "backend": "gpu4pyscf"}
        self.last_report = report
        if report["fatal_environment"]:
            raise HFEnvironmentError(report)
        if report["failed_queries"]:
            raise HFCalculationError(report)
        return np.asarray([r["energy_kcal_mol"] for r in results]), report

    def evaluate(self, xyz):
        return self.evaluate_with_cost(xyz)[0]


def _make_pyscf_mol(pyscf_mod, payload):
    coords_bohr = np.asarray(payload["geometry_bohr"], dtype=np.float64).reshape(-1, 3)
    atom = [(sym, tuple(xyz)) for sym, xyz in zip(payload["symbols"], coords_bohr)]
    mol = pyscf_mod.M(
        atom=atom,
        basis=payload["basis"],
        charge=int(payload.get("charge", 0)),
        spin=int(payload.get("spin", 0)),
        symmetry=bool(payload.get("symmetry", False)),
        unit="Bohr",
        verbose=0,
    )
    diff = float(np.max(np.abs(mol.atom_coords(unit="Bohr").reshape(-1) - coords_bohr.reshape(-1))))
    if diff > 1e-10:
        raise ValueError(f"GPU4PySCF 分子构造改变了规范几何：{diff}")
    return mol, diff


def _preflight_worker(args):
    request = json.loads(Path(args.preflight).read_text(encoding="utf-8"))
    start = time.perf_counter()
    result = {"success": False, "HF_calls": 0, "SCF_calls": 0, "failure_kind": "fatal_environment"}
    try:
        import pyscf
        from pyscf import df as pyscf_df
        import gpu4pyscf
        from gpu4pyscf.dft import rks as gpu_rks

        result["pyscf_version"] = pyscf.__version__
        result["gpu4pyscf_version"] = getattr(gpu4pyscf, "__version__", "unknown")
        if pyscf.__version__ != args.version:
            raise RuntimeError(f"PySCF 版本应为 {args.version}，实际 {pyscf.__version__}")
        if args.gpu4pyscf_version and result["gpu4pyscf_version"] != args.gpu4pyscf_version:
            raise RuntimeError(f"GPU4PySCF 版本应为 {args.gpu4pyscf_version}，实际 {result['gpu4pyscf_version']}")
        contracts = request["contracts"]
        if len(contracts) != len(GPU4PYSCF_RETRY_OPTIONS):
            raise ValueError("预检必须覆盖完整四步固定重试合同")
        payload = contracts[0]
        mol, diff = _make_pyscf_mol(pyscf, payload)
        auxmol = pyscf_df.addons.make_auxmol(mol, auxbasis=payload["auxbasis"])
        if min(int(mol.nao), int(auxmol.nao)) <= 0:
            raise ValueError("轨道或DF辅助基组为空")
        mf = gpu_rks.RKS(mol, xc=payload["method"]).density_fit(auxbasis=payload["auxbasis"])
        mf.grids.atom_grid = tuple(payload["grid"])
        mf.grids.prune = payload["prune"]
        if getattr(mf, "nlc", ""):
            raise ValueError("固定D3(BJ)目标不允许额外VV10非局域相关项")
        result.update(
            success=True, status="passed", failure_kind=None,
            basis={"orbital_functions": int(mol.nao), "jkfit_functions": int(auxmol.nao),
                   "orbital_name": payload["basis"], "jkfit_name": payload["auxbasis"],
                   "geometry_max_difference_bohr": diff, "grid": list(payload["grid"]),
                   "conv_tol": payload["conv_tol"]},
            energy_accuracy_validated=False,
            scope="environment_functional_basis_grid_all_retry_keywords_without_SCF",
        )
    except Exception as error:
        result["error"] = f"{type(error).__name__}: {error}"
    finally:
        result["worker_seconds"] = time.perf_counter() - start
        _write(args.output, result)
    return 0 if result["success"] else 2


def _shard_worker(args):
    request = json.loads(Path(args.shard_worker).read_text(encoding="utf-8"))
    start = time.perf_counter()
    summary = {"completed": 0, "failed": 0, "fatal_environment": False}
    try:
        import pyscf
        import gpu4pyscf
        from gpu4pyscf.dft import rks as gpu_rks

        if pyscf.__version__ != args.version:
            raise RuntimeError(f"PySCF 版本应为 {args.version}，实际 {pyscf.__version__}")
        if args.gpu4pyscf_version and getattr(gpu4pyscf, "__version__", "unknown") != args.gpu4pyscf_version:
            raise RuntimeError(f"GPU4PySCF 版本应为 {args.gpu4pyscf_version}")
        pyscf.lib.num_threads(args.threads)
    except Exception as error:
        summary["fatal_environment"] = True
        summary["error"] = f"{type(error).__name__}: {error}"
        summary["worker_seconds"] = time.perf_counter() - start
        _write(args.output, summary)
        return 2

    fatal = False
    for task in request["tasks"]:
        if fatal:
            break
        query_id = task["query_id"]
        folder = Path(task["folder"])
        attempts = []
        for number, payload in enumerate(task["contracts"]):
            if fatal:
                break
            attempt_dir = folder / f"attempt-{number}"
            attempt_dir.mkdir(exist_ok=True)
            event_path = attempt_dir / "event.json"
            input_path, output_path = attempt_dir / "input.json", attempt_dir / "output.json"
            if event_path.exists():
                event = json.loads(event_path.read_text(encoding="utf-8"))
                if event.get("status") == "completed":
                    attempts.append(event)
                    break
                if event.get("status") == "failed":
                    attempts.append(event)
                    if str(event.get("failure_kind", "")).startswith("fatal"):
                        fatal = True
                        break
                    continue
                raise RuntimeError(f"HF 尝试状态不明，检查工作目录后恢复: {attempt_dir}")
            if input_path.exists() and json.loads(input_path.read_text(encoding="utf-8")) != payload:
                raise ValueError("恢复时 HF 单点输入变化")
            _write(input_path, payload)
            event = {"query_id": query_id, "attempt": number, "status": "running",
                     "backend": "gpu4pyscf", "threads": args.threads, "memory_gib": args.memory_gib}
            _write(event_path, event)
            att_start = time.perf_counter()
            before = resource.getrusage(resource.RUSAGE_SELF)
            raw = {"success": False, "scf_started": False}
            phase = "environment"
            try:
                mol, _ = _make_pyscf_mol(pyscf, payload)
                mf = gpu_rks.RKS(mol, xc=payload["method"]).density_fit(auxbasis=payload["auxbasis"])
                mf.grids.atom_grid = tuple(payload["grid"])
                mf.grids.prune = payload["prune"]
                mf.conv_tol = float(payload["conv_tol"])
                mf.conv_tol_grad = float(payload["conv_tol"])
                mf.init_guess = str(payload["init_guess"])
                mf.max_cycle = int(payload["max_cycle"])
                mf.damp = float(payload["damp"])
                if payload.get("soscf") and hasattr(mf, "newton"):
                    try:
                        mf = mf.newton()
                    except Exception:
                        pass
                compute_start = time.perf_counter()
                phase = "scf"
                raw["scf_started"] = True
                energy = float(mf.kernel())
                raw["compute_seconds"] = time.perf_counter() - compute_start
                if not bool(mf.converged):
                    raw.update(error="SCF did not converge", failure_kind="retryable_scf")
                elif not np.isfinite(energy):
                    raise FloatingPointError("DFT 能量非有限")
                else:
                    raw.update(success=True, energy_hartree=energy,
                               e_disp_hartree=float(getattr(mf, "scf_summary", {}).get("dispersion", 0.0)))
            except Exception as error:
                raw["error"] = f"{type(error).__name__}: {error}"
                raw["failure_kind"] = classify_failure(type(error).__name__, str(error), phase=phase)
            finally:
                after = resource.getrusage(resource.RUSAGE_SELF)
                raw.update(
                    cpu_seconds=after.ru_utime + after.ru_stime - before.ru_utime - before.ru_stime,
                    peak_rss_bytes=after.ru_maxrss * (1 if sys.platform == "darwin" else 1024),
                )
                _write(output_path, raw)
                event.update({k: raw[k] for k in ("cpu_seconds", "peak_rss_bytes", "compute_seconds", "error", "failure_kind", "scf_started") if k in raw})
                if raw.get("success"):
                    event.update(status="completed", energy_kcal_mol=raw["energy_hartree"] * HARTREE_TO_KCAL_MOL)
                else:
                    kind = raw.get("failure_kind", "fatal_worker")
                    event.update(status="failed", error=raw.get("error", "GPU4PySCF attempt failed"), failure_kind=kind)
                    if str(kind).startswith("fatal"):
                        fatal = True
                event["wall_seconds"] = time.perf_counter() - att_start
                _write(event_path, event)
            attempts.append(event)
            if event["status"] == "completed" or fatal:
                break
        res = _finalize_query_result(folder, query_id, attempts)
        if res["status"] == "completed":
            summary["completed"] += 1
        else:
            summary["failed"] += 1
    summary["fatal_environment"] = fatal
    summary["worker_seconds"] = time.perf_counter() - start
    _write(args.output, summary)
    return 0 if not fatal else 2


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight")
    mode.add_argument("--shard-worker")
    parser.add_argument("--output", required=True)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--memory-gib", type=int, default=8)
    parser.add_argument("--version", default="2.15.1")
    parser.add_argument("--gpu4pyscf-version", default=None)
    parsed = parser.parse_args()
    raise SystemExit(_preflight_worker(parsed) if parsed.preflight else _shard_worker(parsed))
