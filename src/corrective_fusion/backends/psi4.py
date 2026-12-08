from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import resource
import shutil
import subprocess
import sys
import threading
import time

import numpy as np

HARTREE_TO_KCAL_MOL = 627.5094740631
ANGSTROM_PER_BOHR = .529177210903
RETRY_OPTIONS = (
    {"scf__guess": "sad", "scf__maxiter": 100},
    {"scf__guess": "gwh", "scf__maxiter": 100},
    {"scf__guess": "gwh", "scf__maxiter": 300},
    {"scf__guess": "gwh", "scf__maxiter": 500, "scf__soscf": True},
)


def _write(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def ensure_single_dft_engine(output_dir, *, backend, tight):
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "backend_identity.json"
    identity = {
        "backend": str(backend),
        "method": "wb97m-d3bj",
        "basis": "def2-tzvppd",
        "grid": [175, 974] if tight else [99, 590],
        "tight": bool(tight),
    }
    if path.exists():
        previous = json.loads(path.read_text(encoding="utf-8"))
        if previous != identity:
            raise ValueError(
                f"同一分子运行目录禁止混用不同 DFT 引擎或积分网格：已有 {previous.get('backend')} 网格 {previous.get('grid')}，"
                f"当前请求 {identity['backend']} 网格 {identity['grid']}"
            )
    else:
        _write(path, identity)
    return identity


@dataclass(frozen=True)
class Psi4Config:
    python: str
    workers: int = 6
    threads: int = 4
    memory_gib: int = 8
    timeout_seconds: float = 7200.
    version: str = "1.10.2"
    tight: bool = False

    @classmethod
    def from_dict(cls, mapping):
        allowed = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in dict(mapping).items() if k in allowed})


def qcschema_input(symbols, xyz, attempt=0, tight=False):
    if attempt not in range(len(RETRY_OPTIONS)):
        raise ValueError("SCF 重试超出冻结顺序")
    xyz = np.asarray(xyz, dtype=np.float64)
    if xyz.shape != (len(symbols), 3) or not np.isfinite(xyz).all():
        raise ValueError("非法 HF 几何")
    return {
        "schema_name": "qcschema_input", "schema_version": 1,
        "molecule": {"schema_name": "qcschema_molecule", "schema_version": 2,
                     "symbols": list(symbols), "geometry": (xyz / ANGSTROM_PER_BOHR).reshape(-1).tolist(),
                     "molecular_charge": 0, "molecular_multiplicity": 1,
                     "fix_com": True, "fix_orientation": True, "fix_symmetry": "c1"},
        "driver": "energy", "model": {"method": "wb97m-d3bj", "basis": "def2-tzvppd"},
        "keywords": {"scf_type": "df", "wcombine": False,
                     "scf__e_convergence": 1e-11 if tight else 1e-9,
                     "scf__d_convergence": 1e-11 if tight else 1e-9,
                     "scf__dft_radial_points": 175 if tight else 99,
                     "scf__dft_spherical_points": 974 if tight else 590,
                     **RETRY_OPTIONS[attempt]},
    }


class HFCalculationError(RuntimeError):
    def __init__(self, report):
        self.report = report
        super().__init__("域内 HF 失败；失败点与全部尝试已保留，不替换或赋零权重")


class HFEnvironmentError(HFCalculationError):
    def __init__(self, report):
        self.report = report
        RuntimeError.__init__(self, "HF 环境或固定配置不可用；停止新计算，不按 SCF 未收敛重复重试")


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
                           "permission denied", "could not find", "unrecognized functional")
    if any(signal in text for signal in environment_signals):
        return "fatal_environment"
    numerical_signals = ("could not converge scf", "scf failed to converge", "scf convergence",
                         "scf iterations", "diis", "cholesky decomposition", "matrix power",
                         "linear dependence", "non-finite energy")
    return "retryable_scf" if any(signal in text for signal in numerical_signals) else "fatal_worker"


def _command(python, mode, input_path, output_path, config):

    return [python, "-c", "import runpy,sys; runpy.run_path(sys.argv.pop(1), run_name='__main__')",
            str(Path(__file__).resolve()), mode, str(input_path), "--output", str(output_path),
            "--threads", str(config.threads), "--memory-gib", str(config.memory_gib),
            "--version", config.version]


class Psi4Energy:
    def __init__(self, domain, config, output_dir, *, preflight_backend=None):
        self.domain = domain
        self.config = config if isinstance(config, Psi4Config) else Psi4Config.from_dict(config)
        if min(self.config.workers, self.config.threads, self.config.memory_gib, self.config.timeout_seconds) <= 0:
            raise ValueError("DFT 并发、线程、内存和超时必须为正")
        self.output_dir = Path(output_dir).resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.backend_identity = ensure_single_dft_engine(self.output_dir, backend="psi4", tight=self.config.tight)
        self.last_report, self.events, self._serial = None, [], 0
        self._fatal = threading.Event()
        self._preflight_backend = preflight_backend
        self.preflight_report = self.preflight()

    def preflight(self):

        contracts = [qcschema_input(self.domain.symbols, self.domain.reference, attempt, self.config.tight)
                     for attempt in range(len(RETRY_OPTIONS))]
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
                    raise FileNotFoundError(f"Psi4 解释器不可执行：{self.config.python}")
                output = folder / "output.json"
                result = subprocess.run(_command(interpreter, "--preflight", folder / "input.json", output, self.config),
                                        cwd=folder, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT,
                                        timeout=min(60.0, self.config.timeout_seconds), check=False)
                report = json.loads(output.read_text()) if output.exists() else {
                    "success": False, "failure_kind": "fatal_environment", "HF_calls": 0,
                    "error": f"环境预检进程退出 {result.returncode}，未返回结构化结果"}
                report["returncode"] = result.returncode
                if result.returncode != 0:
                    report["success"] = False
            if report.get("success") and (report.get("psi4_version") != self.config.version or report.get("HF_calls") != 0):
                raise ValueError("预检版本或零SCF调用合同不符")
        except Exception as error:
            report.update(success=False, failure_kind="fatal_environment", error=f"{type(error).__name__}: {error}")
        report.update(wall_seconds=time.perf_counter() - started, directory=str(folder), configuration=asdict(self.config))
        _write(folder / "report.json", report)
        _write(self.output_dir / "preflight.json", report)
        if not report.get("success"):
            self._fatal.set()
            self.last_report = {"queries": [], "hf_calls": 0, "executed_calls": 0, "failed_queries": 0,
                                "fatal_environment": True, "preflight": report,
                                "batch_wall_seconds": report["wall_seconds"]}
            raise HFEnvironmentError(self.last_report)
        return report

    def _query(self, xyz, query_id, retry_failed=False):
        if not query_id or query_id in (".", "..") or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_." for c in query_id):
            raise ValueError("query_id 必须是稳定的简单文件名")
        folder = self.output_dir / query_id
        folder.mkdir(exist_ok=True)
        request = {"xyz_angstrom": xyz.tolist(), "symbols": self.domain.symbols,
                   "configuration": asdict(self.config), "query_id": query_id,
                   "hf_contract": [qcschema_input(self.domain.symbols, xyz, attempt, self.config.tight)
                                   for attempt in range(len(RETRY_OPTIONS))]}
        request_path, result_path = folder / "request.json", folder / "result.json"
        if request_path.exists():
            if json.loads(request_path.read_text()) != request:
                raise ValueError(f"恢复输入改变: {query_id}")
        else:
            _write(request_path, request)
        if result_path.exists():
            previous = json.loads(result_path.read_text())
            if str(previous.get("failure_kind", "")).startswith("fatal"):
                self._fatal.set()
            if previous["status"] == "completed" or not retry_failed:
                return {**previous, "reused": True}

            return {**previous, "reused": True}
        if self._fatal.is_set():
            return {"query_id": query_id, "status": "not_started", "energy_kcal_mol": None,
                    "attempts": [], "hf_calls": 0, "scf_calls": 0, "retries": 0,
                    "wall_seconds": 0.0, "cpu_seconds": 0.0, "reused": False,
                    "failure_kind": "fatal_environment", "reason": "earlier_worker_fatal"}
        attempts = []
        for number in range(len(RETRY_OPTIONS)):
            if self._fatal.is_set():
                break
            attempt_dir = folder / f"attempt-{number}"
            attempt_dir.mkdir(exist_ok=True)
            event_path = attempt_dir / "event.json"
            input_path, output_path = attempt_dir / "input.json", attempt_dir / "output.json"
            payload = qcschema_input(self.domain.symbols, xyz, number, self.config.tight)
            if event_path.exists():
                event = json.loads(event_path.read_text())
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
            if input_path.exists() and json.loads(input_path.read_text()) != payload:
                raise ValueError("恢复时 HF 单点输入变化")
            _write(input_path, payload)
            event = {"query_id": query_id, "attempt": number, "status": "running",
                     "threads": self.config.threads, "memory_gib": self.config.memory_gib}
            _write(event_path, event)

            command = _command(self.config.python, "--worker", input_path, output_path, self.config)
            start = time.perf_counter()
            try:
                proc = subprocess.run(command, cwd=attempt_dir, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT,
                                      timeout=self.config.timeout_seconds, check=False)
                event["returncode"] = proc.returncode
                raw = json.loads(output_path.read_text()) if output_path.exists() else {}
                event.update({k: raw[k] for k in ("cpu_seconds", "peak_rss_bytes", "compute_seconds", "error", "failure_kind", "scf_started") if k in raw})
                if proc.returncode == 0 and raw.get("success"):
                    event.update(status="completed", energy_kcal_mol=raw["energy_hartree"] * HARTREE_TO_KCAL_MOL)
                else:
                    kind = raw.get("failure_kind", "fatal_worker")
                    event.update(status="failed", error=raw.get("error", f"worker exited {proc.returncode}"), failure_kind=kind)
                    if kind.startswith("fatal"):
                        self._fatal.set()
            except subprocess.TimeoutExpired:
                event.update(status="failed", failure_kind="retryable_scf", scf_started=True, error="固定 SCF 尝试超时")
            except (OSError, ValueError) as error:
                event.update(status="failed", failure_kind="fatal_environment", scf_started=False,
                             error=f"{type(error).__name__}: {error}")
                self._fatal.set()
            finally:
                event["wall_seconds"] = time.perf_counter() - start
                _write(event_path, event)
            attempts.append(event)
            if event["status"] == "completed":
                break
            if str(event.get("failure_kind", "")).startswith("fatal"):
                break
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
        _write(result_path, result)
        return result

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
        with ThreadPoolExecutor(max_workers=self.config.workers) as pool:
            results = list(pool.map(lambda item: self._query(*item), zip(xyz, query_ids)))
        self.events.extend(event for row in results if not row["reused"] for event in row["attempts"])
        report = {"queries": results, "hf_calls": sum(r["hf_calls"] for r in results),
                  "executed_calls": sum(r["hf_calls"] for r in results if not r["reused"]),
                  "failed_queries": sum(r["status"] != "completed" for r in results),
                  "cold_process_seconds": sum(r["wall_seconds"] for r in results),
                  "batch_wall_seconds": time.perf_counter() - start,
                  "cpu_seconds": sum(r["cpu_seconds"] for r in results),
                  "scf_calls": sum(r.get("scf_calls", r["hf_calls"]) for r in results),
                  "not_started_queries": sum(r["status"] == "not_started" for r in results),
                  "fatal_environment": self._fatal.is_set(), "preflight": self.preflight_report}
        self.last_report = report
        if report["fatal_environment"]:
            raise HFEnvironmentError(report)
        if report["failed_queries"]:
            raise HFCalculationError(report)
        return np.asarray([r["energy_kcal_mol"] for r in results]), report

    def evaluate(self, xyz):
        return self.evaluate_with_cost(xyz)[0]


def _preflight_worker(args):
    request = json.loads(Path(args.preflight).read_text())
    start = time.perf_counter()
    result = {"success": False, "HF_calls": 0, "SCF_calls": 0, "failure_kind": "fatal_environment"}
    try:
        import psi4
        import qcengine
        from psi4.driver.procrouting.empirical_dispersion import EmpiricalDispersion

        result["psi4_version"] = psi4.__version__
        if psi4.__version__ != args.version:
            raise RuntimeError(f"Psi4 版本应为 {args.version}，实际 {psi4.__version__}")
        psi4.set_num_threads(args.threads)
        psi4.set_memory(f"{args.memory_gib} GiB", quiet=True)
        contracts = request["contracts"]
        if len(contracts) != len(RETRY_OPTIONS):
            raise ValueError("预检必须覆盖完整四步固定重试合同")
        settings, basis_details = [], None
        for attempt, payload in enumerate(contracts):
            psi4.core.clean_options()
            psi4.set_options(payload["keywords"])
            functional, dispersion = psi4.driver.dft.build_superfunctional(payload["model"]["method"], restricted=True)
            if functional.needs_vv10():
                raise ValueError("固定D3(BJ)目标不允许额外VV10项")
            expected = {"E_CONVERGENCE": payload["keywords"]["scf__e_convergence"],
                        "D_CONVERGENCE": payload["keywords"]["scf__d_convergence"],
                        "DFT_RADIAL_POINTS": payload["keywords"]["scf__dft_radial_points"],
                        "DFT_SPHERICAL_POINTS": payload["keywords"]["scf__dft_spherical_points"],
                        "SCF_TYPE": "DF", "WCOMBINE": False,
                        "GUESS": payload["keywords"]["scf__guess"].upper(),
                        "MAXITER": payload["keywords"]["scf__maxiter"],
                        "SOSCF": payload["keywords"].get("scf__soscf", False)}
            actual = {key: psi4.core.get_option("SCF", key) for key in expected}
            if actual != expected:
                raise ValueError(f"Psi4实际选项与合同不符：{actual}")
            settings.append({"attempt": attempt, "options": actual, "functional_name": functional.name(),
                             "needs_vv10": False, "dispersion": dispersion})
            if attempt == 0:
                molecule = psi4.core.Molecule.from_schema(payload["molecule"])
                molecule.update_geometry()
                difference = float(np.max(np.abs(molecule.geometry().to_array().reshape(-1) - payload["molecule"]["geometry"])))
                if difference > 1e-10:
                    raise ValueError("预检分子构造改变了规范几何")
                basis = psi4.core.BasisSet.build(molecule, "ORBITAL", payload["model"]["basis"], quiet=True)
                auxiliary = psi4.core.BasisSet.build(molecule, "DF_BASIS_SCF", "", fitrole="JKFIT",
                                                     other=payload["model"]["basis"], quiet=True)
                if min(basis.nbf(), auxiliary.nbf()) <= 0:
                    raise ValueError("轨道或DF辅助基组为空")
                empirical = EmpiricalDispersion(name_hint=payload["model"]["method"])
                if empirical.engine not in {"libdisp", "nl"}:
                    qcengine.get_program(empirical.engine, check=True)
                basis_details = {"orbital_functions": basis.nbf(), "jkfit_functions": auxiliary.nbf(),
                                 "orbital_name": basis.name(), "jkfit_name": auxiliary.name(),
                                 "geometry_max_difference_bohr": difference, "dispersion_engine": empirical.engine}
        result.update(success=True, status="passed", failure_kind=None, settings=settings, basis=basis_details,
                      energy_accuracy_validated=False, scope="environment_functional_basis_all_retry_keywords_without_SCF")
    except Exception as error:
        result["error"] = f"{type(error).__name__}: {error}"
    finally:
        result["worker_seconds"] = time.perf_counter() - start
        _write(args.output, result)
    return 0 if result["success"] else 2


def _worker(args):
    payload = json.loads(Path(args.worker).read_text())
    start = time.perf_counter()
    before = resource.getrusage(resource.RUSAGE_SELF)
    result = {"success": False, "scf_started": False}
    phase = "environment"
    try:
        import psi4

        if psi4.__version__ != args.version:
            raise RuntimeError(f"Psi4 版本应为 {args.version}，实际 {psi4.__version__}")
        psi4.set_num_threads(args.threads)
        psi4.set_memory(f"{args.memory_gib} GiB", quiet=True)
        scratch = Path(args.output).parent / "scratch"
        scratch.mkdir(exist_ok=True)
        psi4.core.IOManager.shared_object().set_default_path(str(scratch))
        compute_start = time.perf_counter()
        phase = "scf"
        result["scf_started"] = True
        raw = psi4.schema_wrapper.run_qcschema(payload, clean=True, postclean=True)
        result["compute_seconds"] = time.perf_counter() - compute_start
        atomic = json.loads(raw.json())
        if not atomic.get("success"):
            error = atomic.get("error", {})
            error_type = error.get("error_type", "UnknownError") if isinstance(error, dict) else "UnknownError"
            message = error.get("error_message", str(error)) if isinstance(error, dict) else str(error)
            result.update(error=f"{error_type}: {message}", failure_kind=classify_failure(error_type, message))
        else:
            if np.max(np.abs(np.asarray(atomic["molecule"]["geometry"]).reshape(-1) - payload["molecule"]["geometry"])) > 1e-10:
                raise ValueError("Psi4 返回几何发生改变")
            energy = float(atomic["properties"]["return_energy"])
            if not np.isfinite(energy):
                raise FloatingPointError("DFT 能量非有限")
            result.update(success=True, energy_hartree=energy)
    except Exception as error:
        result["error"] = f"{type(error).__name__}: {error}"
        result["failure_kind"] = classify_failure(type(error).__name__, str(error), phase=phase)
    finally:
        after = resource.getrusage(resource.RUSAGE_SELF)
        result.update(worker_seconds=time.perf_counter() - start,
                      cpu_seconds=after.ru_utime + after.ru_stime - before.ru_utime - before.ru_stime,
                      peak_rss_bytes=after.ru_maxrss * (1 if sys.platform == "darwin" else 1024))
        _write(args.output, result)
    return 0 if result["success"] else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--worker")
    mode.add_argument("--preflight")
    parser.add_argument("--output", required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--memory-gib", type=int, default=8)
    parser.add_argument("--version", default="1.10.2")
    parsed = parser.parse_args()
    raise SystemExit(_preflight_worker(parsed) if parsed.preflight else _worker(parsed))
