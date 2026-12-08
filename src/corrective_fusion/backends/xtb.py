from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time

import numpy as np

from .psi4 import HARTREE_TO_KCAL_MOL


def _write(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


class XTBFailure(RuntimeError):
    def __init__(self, report):
        self.report = report
        super().__init__("GFN2-xTB 控制变量失败；保留全部点与成本，不用零能量代替")


class GFN2Energy:
    def __init__(self, executable, atomic_numbers, output_dir, *, threads=1, workers=1,
                 timeout_seconds=600., version="6.7.1"):
        self.executable = str(Path(executable).expanduser().resolve())
        if not Path(self.executable).is_file():
            raise FileNotFoundError("需要显式本地 xTB 可执行程序，不自动下载")
        self.atomic_numbers = np.asarray(atomic_numbers, dtype=int)
        symbols = {1:"H",6:"C",7:"N",8:"O"}
        try:
            self.symbols = [symbols[z] for z in self.atomic_numbers]
        except KeyError as error:
            raise ValueError("本论文 GFN2 控制变量仅接受 CHNO 分子") from error
        if threads < 1 or workers < 1 or timeout_seconds <= 0:
            raise ValueError("xTB 线程、并发与超时必须为正")
        self.threads, self.workers, self.timeout_seconds = threads, workers, timeout_seconds
        self.output_dir = Path(output_dir).resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.events, self.last_report, self._serial = [], None, 0
        start = time.perf_counter()
        result = subprocess.run([self.executable, "--version"], capture_output=True, text=True, check=True)
        if not re.search(r"xtb version\s+" + re.escape(version) + r"\b", result.stdout + result.stderr):
            raise RuntimeError(f"xTB 版本必须为 {version}")
        self.version = version
        self.events.append({"kind":"reference_control_setup", "control":"GFN2-xTB",
                            "wall_seconds":time.perf_counter()-start})

    def _query(self, xyz, query_id):
        if not query_id or query_id in (".","..") or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_." for c in query_id):
            raise ValueError("控制变量 query_id 必须是简单文件名")
        directory = self.output_dir / query_id
        directory.mkdir(exist_ok=True)
        request = {"xyz_angstrom":xyz.tolist(), "atomic_numbers":self.atomic_numbers.tolist(),
                   "method":"GFN2-xTB", "charge":0, "unpaired_electrons":0, "accuracy":1.,
                   "version":self.version, "threads":self.threads, "timeout_seconds":self.timeout_seconds}
        request_path, result_path = directory / "request.json", directory / "result.json"
        if request_path.exists():
            if json.loads(request_path.read_text()) != request:
                raise ValueError(f"xTB 恢复输入改变: {query_id}")
            if result_path.exists():
                return {**json.loads(result_path.read_text()), "reused":True}
            raise RuntimeError(f"xTB 单点状态不明，先诊断再恢复: {directory}")
        _write(request_path, request)
        geometry = directory / "input.xyz"
        with geometry.open("w") as handle:
            handle.write(f"{len(xyz)}\nGFN2 reference control; atom order frozen\n")
            for symbol, point in zip(self.symbols, xyz):
                handle.write(symbol + " " + " ".join(f"{v:.17g}" for v in point) + "\n")
        command = [self.executable, str(geometry), "--gfn", "2", "--chrg", "0", "--uhf", "0", "--acc", "1.0"]
        env = {**os.environ, **{key:str(self.threads) for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS")}}
        record = {"kind":"reference_control", "control":"GFN2-xTB", "query_id":query_id,
                  "status":"failed", "calls":1, "threads":self.threads, "energy_kcal_mol":None,
                  "reused":False}
        start = time.perf_counter()
        try:
            with tempfile.TemporaryFile(mode="w+t", encoding="utf-8", errors="replace") as stream:
                proc = subprocess.run(command, cwd=directory, env=env, stdout=stream, stderr=subprocess.STDOUT,
                                      timeout=self.timeout_seconds, check=False)
                stream.seek(0)
                log = stream.read()
            energies = re.findall(r"TOTAL ENERGY\s+(-?\d+\.\d+(?:[Ee][+-]?\d+)?)", log)
            if proc.returncode != 0 or not energies or (directory / "NOT_CONVERGED").exists() or "SCC is NOT converged" in log:
                raise RuntimeError(f"xTB 单点失败，returncode={proc.returncode}")
            energy = float(energies[-1])*HARTREE_TO_KCAL_MOL
            if not np.isfinite(energy):
                raise FloatingPointError("xTB 能量非有限")
            record.update(status="completed", energy_kcal_mol=energy, returncode=proc.returncode)
        except Exception as error:
            record["error"] = f"{type(error).__name__}: {error}"
        finally:
            record["wall_seconds"] = time.perf_counter()-start
            _write(result_path, record)
        return record

    def evaluate_with_cost(self, xyz, query_ids=None):
        xyz = np.asarray(xyz,dtype=np.float64).reshape(-1,len(self.atomic_numbers),3)
        if not np.isfinite(xyz).all():
            raise ValueError("xTB 控制变量几何非有限")
        if query_ids is None:
            query_ids = [f"control-{self._serial+i:09d}" for i in range(len(xyz))]
            self._serial += len(xyz)
        if len(query_ids) != len(xyz) or len(set(query_ids)) != len(query_ids):
            raise ValueError("每个控制点需要唯一 query_id")
        start = time.perf_counter()
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            rows = list(pool.map(lambda item:self._query(*item),zip(xyz,query_ids)))
        self.events.extend(row for row in rows if not row["reused"])
        report = {"queries":rows, "control_calls":len(rows),
                  "executed_calls":sum(not r["reused"] for r in rows),
                  "failed_queries":sum(r["status"] != "completed" for r in rows),
                  "cold_process_seconds":sum(r["wall_seconds"] for r in rows),
                  "batch_wall_seconds":time.perf_counter()-start}
        self.last_report = report
        if report["failed_queries"]:
            raise XTBFailure(report)
        return np.asarray([r["energy_kcal_mol"] for r in rows]), report

    def evaluate(self, xyz):
        return self.evaluate_with_cost(xyz)[0]


XTBPotential = GFN2Energy
