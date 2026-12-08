from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time

import numpy as np

from .coordinates import MolecularDomain, build_zmatrix
from ..molecules import molecule_id, molecule_label, MOLECULE_CHOICES

MOLECULES = {
    "D0": ("[CH3:1][N:2]([CH2:3][CH2:4][OH:5])[CH2:6][CH2:7][OH:8]", "CRVGTESFCCXCTH-UHFFFAOYSA-N", [4, 3, 2, 1]),
    "F1": ("[CH3:1][CH2:2][C@@H:3]([OH:4])[CH2:5][OH:6]", "BMRWNKZVCUKKSR-SCSAIBSYSA-N", [5, 4, 2, 3]),
    "F2": ("[CH3:1][NH:2][CH2:3][CH2:4][OH:5]", "OPKOKAMJFNKNAS-UHFFFAOYSA-N", [4, 3, 2, 1]),
    "F3": ("[CH3:1][O:2][C:3]([CH3:4])([CH3:5])[CH2:6][OH:7]", "VMPUAIZSESMILD-UHFFFAOYSA-N", [6, 5, 2, 1]),
    "F4": ("[OH:1][CH2:2][CH2:3][O:4][CH2:5][CH2:6][OH:7]", "MTHSVFCYNBDYFN-UHFFFAOYSA-N", [0, 1, 2, 3]),
}


def validate_frozen_identity(molecule, domain):
    molecule = molecule_id(molecule)
    if molecule not in MOLECULES:
        raise ValueError("分子不属于当前固定D0/F1–F4名单")
    _, key, rotor = MOLECULES[molecule]
    record = domain.record
    if (record.get("molecule") != molecule or record.get("inchikey") != key
            or record.get("main_torsion_indices") != rotor):
        raise ValueError("分子标签、连接/立体身份或原子映射与冻结物理对象不一致")
    if record.get("status") != "frozen" or record.get("HF_permitted") is not True:
        raise ValueError("需要冻结的分子域才能进行物理查询")


def _write(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def prepare_conformers(molecule, output_dir, seed=1024, count=16):
    molecule = molecule_id(molecule)
    import rdkit
    from rdkit import Chem
    from rdkit.Chem import AllChem

    if rdkit.__version__ != "2026.03.6":
        raise RuntimeError("冻结制备需要 RDKit 2026.03.6")
    output_dir = Path(output_dir)
    identity_path = output_dir / "identity.json"
    if identity_path.exists():
        previous = json.loads(identity_path.read_text())
        if (previous["molecule"], previous["seed"], previous["conformer_count"]) != (molecule, seed, count):
            raise ValueError("已有制备输入与请求不同")
        if not all((output_dir / f"conf-{i:03d}.xyz").is_file() for i in range(count)):
            raise RuntimeError("初始构象写入不完整；保留目录，先诊断再恢复")
        return previous
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError("不覆盖身份不明的已有制备目录")
    smiles, expected_key, torsion = MOLECULES[molecule]
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    key = Chem.MolToInchiKey(mol)
    if key != expected_key or Chem.GetFormalCharge(mol) != 0 or len(Chem.GetMolFrags(mol)) != 1:
        raise ValueError("分子身份与配置不一致")
    centers = Chem.FindMolChiralCenters(mol, includeUnassigned=True)
    declared = [{"center": i, "cip": label, "neighbors": sorted(a.GetIdx() for a in mol.GetAtomWithIdx(i).GetNeighbors())}
                for i, label in centers if mol.GetAtomWithIdx(i).GetAtomicNum() == 6]
    if any(item["cip"] == "?" for item in declared) or (molecule == "F1" and [(d["center"], d["cip"]) for d in declared] != [(2, "R")]):
        raise ValueError("声明碳手性未确定或不是1,2-BDO（F1）的R构型")
    params = AllChem.ETKDGv3()
    params.randomSeed, params.numThreads, params.pruneRmsThresh, params.enforceChirality = seed, 1, -1., True
    conformers = list(AllChem.EmbedMultipleConfs(mol, numConfs=count, params=params))
    if len(conformers) != count:
        raise RuntimeError("初始构象生成不完整，不换种子补齐成功数")
    output_dir.mkdir(parents=True, exist_ok=True)
    symbols = [atom.GetSymbol() for atom in mol.GetAtoms()]
    for i, conf in enumerate(conformers):
        xyz = mol.GetConformer(conf).GetPositions()
        with (output_dir / f"conf-{i:03d}.xyz").open("w", encoding="utf-8") as handle:
            handle.write(f"{len(symbols)}\n{molecule} ETKDGv3; atom map=row+1\n")
            for symbol, row in zip(symbols, xyz):
                handle.write(symbol + " " + " ".join(f"{v:.17g}" for v in row) + "\n")
    identity = {"molecule": molecule, "molecule_label": molecule_label(molecule), "inchikey": key, "mapped_heavy_smiles": smiles,
                "symbols": symbols, "atomic_numbers": [a.GetAtomicNum() for a in mol.GetAtoms()],
                "atom_maps": list(range(1, len(symbols) + 1)), "charge": 0, "multiplicity": 1,
                "bonds": [[b.GetBeginAtomIdx(), b.GetEndAtomIdx(), b.GetBondTypeAsDouble()] for b in mol.GetBonds()],
                "declared_carbon_stereo": declared, "main_torsion_indices": torsion,
                "rdkit_version": rdkit.__version__, "seed": seed, "conformer_count": count,
                "status": "prepared", "HF_permitted": False}
    _write(identity_path, identity)
    return identity


def read_xyz(path, expected_symbols):
    rows = Path(path).read_text().splitlines()
    if int(rows[0]) != len(expected_symbols) or len(rows) < len(expected_symbols) + 2:
        raise ValueError("XYZ 原子数不匹配")
    tokens = [line.split() for line in rows[2:2 + len(expected_symbols)]]
    if [row[0] for row in tokens] != list(expected_symbols):
        raise ValueError("XYZ 原子序发生改变")
    return np.asarray([[float(x) for x in row[1:4]] for row in tokens], dtype=np.float64)


def optimize_xtb(input_dir, executable, threads=4, timeout_seconds=3600):
    input_dir = Path(input_dir).resolve()
    executable = str(Path(executable).expanduser().resolve())
    identity = json.loads((input_dir / "identity.json").read_text())
    version = subprocess.run([executable, "--version"], capture_output=True, text=True, check=True)
    if not re.search(r"xtb version\s+6\.7\.1\b", version.stdout + version.stderr):
        raise RuntimeError("冻结制备需要 xTB 6.7.1")
    output = input_dir / "xtb"
    output.mkdir(exist_ok=True)
    records = []
    for i in range(identity["conformer_count"]):
        name = f"conf-{i:03d}"
        folder = output / name
        folder.mkdir(exist_ok=True)
        record_path = folder / "result.json"
        if record_path.exists():
            record = json.loads(record_path.read_text())
            if record["status"] != "completed":
                raise RuntimeError(f"已保存的 xTB 失败不自动重试: {name}")
            read_xyz(folder / "xtbopt.xyz", identity["symbols"])
            records.append(record)
            continue
        input_xyz = read_xyz(input_dir / f"{name}.xyz", identity["symbols"])
        if (folder / "request.json").exists():
            raise RuntimeError(f"xTB 运行状态不明，需检查后恢复: {folder}")
        command = [executable, str(input_dir / f"{name}.xyz"), "--gfn", "2", "--chrg", "0", "--uhf", "0", "--opt", "tight"]
        _write(folder / "request.json", {"xyz": input_xyz.tolist(), "command": command, "threads": threads})
        env = {**os.environ, **{key: str(threads) for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")}}
        start = time.perf_counter()
        record = {"name": name, "status": "failed", "threads": threads, "energy_hartree": None}
        try:
            with tempfile.TemporaryFile(mode="w+t", encoding="utf-8", errors="replace") as stream:
                proc = subprocess.run(command, cwd=folder, env=env, stdout=stream, stderr=subprocess.STDOUT,
                                      timeout=timeout_seconds, check=False)
                stream.seek(0)
                log = stream.read()
            energies = re.findall(r"TOTAL ENERGY\s+(-?\d+\.\d+)", log)
            if proc.returncode != 0 or not energies or "GEOMETRY OPTIMIZATION CONVERGED" not in log or (folder / "NOT_CONVERGED").exists():
                raise RuntimeError("xTB 未收敛，不删除失败构象")
            read_xyz(folder / "xtbopt.xyz", identity["symbols"])
            record.update(status="completed", energy_hartree=float(energies[-1]))
        except Exception as error:
            record["error"] = f"{type(error).__name__}: {error}"
        finally:
            record["wall_seconds"] = time.perf_counter() - start
            _write(record_path, record)
        records.append(record)
        if record["status"] != "completed":
            raise RuntimeError(f"xTB 失败，停止后续作业: {name}")
    _write(output / "summary.json", {"records": records, "version": "6.7.1", "threads": threads})
    return records


def freeze_domain(input_dir):
    from rdkit import Chem

    input_dir = Path(input_dir)
    frozen = input_dir / "domain.json"
    if frozen.exists():
        return MolecularDomain.from_json(frozen)
    identity = json.loads((input_dir / "identity.json").read_text())
    records = json.loads((input_dir / "xtb/summary.json").read_text())["records"]
    if len(records) != identity["conformer_count"] or any(r["status"] != "completed" for r in records):
        raise ValueError("必须完成全部初始构象，不能只选择成功优化子集")
    reference = min(records, key=lambda r: (r["energy_hartree"], r["name"]))
    xyz = read_xyz(input_dir / "xtb" / reference["name"] / "xtbopt.xyz", identity["symbols"])

    mol = Chem.AddHs(Chem.MolFromSmiles(identity["mapped_heavy_smiles"]))
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    conf = Chem.Conformer(len(identity["symbols"]))
    for i, row in enumerate(xyz):
        conf.SetAtomPosition(i, row)
    mol.RemoveAllConformers()
    mol.AddConformer(conf)
    Chem.AssignAtomChiralTagsFromStructure(mol, replaceExistingTags=True)
    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    perceived = dict(Chem.FindMolChiralCenters(mol, includeUnassigned=True))
    stereo = []
    for item in identity["declared_carbon_stereo"]:
        if perceived.get(item["center"]) != item["cip"]:
            raise ValueError("xTB 参考构象未保留声明碳手性")
        a, b, c, d = item["neighbors"]
        value = np.linalg.det(np.stack([xyz[a] - xyz[d], xyz[b] - xyz[d], xyz[c] - xyz[d]]))
        if abs(value) < 1e-8:
            raise ValueError("声明碳手性参考退化")
        stereo.append({**item, "sign": int(np.sign(value))})
    bases, zmat = build_zmatrix(identity["atomic_numbers"], identity["bonds"], xyz)

    radii = {1: .31, 6: .76, 7: .71, 8: .66}
    record = {**identity, "reference_angstrom": xyz.tolist(), "reference_conformer": reference["name"],
              "base_atoms": bases, "z_matrix": zmat, "carbon_stereocenters": stereo,
              "covalent_radii_angstrom": [radii[z] for z in identity["atomic_numbers"]],
              "status": "frozen", "HF_permitted": True, "xtb_version": "6.7.1"}
    domain = MolecularDomain(record)
    _write(frozen, record)
    return domain


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["embed", "optimize", "freeze"])
    parser.add_argument("--molecule", type=molecule_id, choices=MOLECULE_CHOICES)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--xtb")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.stage == "embed":
        if args.molecule is None:
            parser.error("embed 需要 --molecule")
        prepare_conformers(args.molecule, args.output_dir)
    elif args.stage == "optimize":
        if args.xtb is None:
            parser.error("optimize 需要显式 --xtb 路径")
        optimize_xtb(args.output_dir, args.xtb, args.threads)
    else:
        freeze_domain(args.output_dir)
