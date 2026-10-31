from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

ROOT_SEED = 1024
WIDTHS = (32, 48, 64, 96, 128)
MOLECULE_CODES = {"aspirin": 101, "3bpa": 202}
ROLE_CODES = {"ref": 1, "fit": 2, "test": 3}


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def seed_pair(molecule: str, role: str, replica: int, root_seed: int = ROOT_SEED):

    if molecule not in MOLECULE_CODES or role not in ROLE_CODES or replica < 0:
        raise ValueError("未知正式机制体系、角色或副本编号")
    prefix = [root_seed, MOLECULE_CODES[molecule], ROLE_CODES[role], replica]
    return tuple(int(np.random.SeedSequence(prefix + [stream]).generate_state(1)[0]) for stream in (0, 1))


def training_jobs(molecule: str, conditional_aspirin: bool = False, *, root_seed: int = ROOT_SEED):

    if molecule not in MOLECULE_CODES:
        raise ValueError("正式训练表仅含 aspirin 和 3bpa")
    jobs, streams = [], set()
    roles = {"ref": ((128,), 4), "fit": (WIDTHS, 12), "test": ((32, 96, 128), 32)}
    if molecule == "3bpa":
        roles["test"] = ((32, 64, 96, 128), 32)
    for role, (widths, count) in roles.items():
        for replica in range(count):
            seeds = seed_pair(molecule, role, replica, root_seed)
            if any(seed in streams for seed in seeds) or seeds[0] == seeds[1]:
                raise ValueError("正式随机流发生碰撞")
            streams.update(seeds)
            for width in widths:
                jobs.append(dict(molecule=molecule, role=role, replica=replica, width=width,
                                 init_seed=seeds[0], data_seed=seeds[1], conditional=False))
    if molecule == "aspirin" and conditional_aspirin:
        for replica in range(16):
            seeds = seed_pair(molecule, "test", replica, root_seed)
            for width in (48, 64):
                jobs.append(dict(molecule=molecule, role="test", replica=replica, width=width,
                                 init_seed=seeds[0], data_seed=seeds[1], conditional=True))
    return jobs


def proportional_block_counts(total: int):
    roles = ("train", "valid", "main", "outer")
    weights = np.array([10, 3, 21, 21], dtype=np.int64)
    counts, remainder = total * weights // weights.sum(), total * weights % weights.sum()
    for index in np.argsort(-remainder, kind="stable")[:total - int(counts.sum())]:
        counts[index] += 1
    if np.any(counts < 1):
        raise ValueError("完整时间块不足以覆盖四种角色")
    return dict(zip(roles, map(int, counts)))


def rmd17_splits(old_indices, *, sizes=None, calibration_size=256, seed=ROOT_SEED,
                 block_width=10000, guard=1000):
    old = np.asarray(old_indices, dtype=np.int64)
    if old.ndim != 1 or not len(old) or np.any(old < 0) or len(np.unique(old)) != len(old):
        raise ValueError("old_indices 必须是唯一非负一维索引")
    if not 0 <= 2 * guard < block_width:
        raise ValueError("时间块保护间隔无效")
    sizes = sizes or {"train": 950, "valid": 50, "main": 8192, "outer": 8192}
    counts = proportional_block_counts((int(old.max()) + 1) // block_width)
    rng = np.random.default_rng(seed)
    blocks = rng.permutation(sum(counts.values()))
    interior = (old % block_width >= guard) & (old % block_width < block_width - guard)
    result, role_blocks, start = {}, {}, 0
    for role, count in counts.items():
        chosen = blocks[start:start + count]
        start += count
        candidates = np.flatnonzero(interior & np.isin(old // block_width, chosen))
        if len(candidates) < sizes[role]:
            raise ValueError(f"{role} 可用构象 {len(candidates)} 少于 {sizes[role]}")
        result[role] = np.sort(rng.choice(candidates, sizes[role], replace=False))
        role_blocks[role] = sorted(chosen.tolist())
    joined = np.concatenate(list(result.values()))
    if len(np.unique(joined)) != len(joined):
        raise AssertionError("不同角色的构象重叠")
    if not 1 < calibration_size <= len(result["main"]):
        raise ValueError("校准样本量必须在 [2,N] 内")
    calibration = np.sort(rng.choice(len(result["main"]), calibration_size, replace=False))
    return result, role_blocks, calibration


def geometric_split_3bpa(numbers, coordinates, main_size=1000):
    xyz = np.asarray(coordinates, dtype=np.float64)
    numbers = np.asarray(numbers, dtype=int)
    if xyz.ndim != 3 or xyz.shape[1:] != (len(numbers), 3) or not np.isfinite(xyz).all():
        raise ValueError("3BPA 几何/原子序输入不合法")
    if not 0 < main_size < len(xyz):
        raise ValueError("主池必须是测试几何的真子集")
    heavy = np.flatnonzero(numbers > 1)
    pairs = [(i, j) for k, i in enumerate(heavy) for j in heavy[k + 1:]]
    if not pairs:
        raise ValueError("至少需要两个重原子")
    distances = np.column_stack([np.linalg.norm(xyz[:, i] - xyz[:, j], axis=1) for i, j in pairs])
    distances = distances[:, ~np.all(distances == 0, axis=0)]
    median = np.median(distances, axis=0)
    if not len(median) or np.any(median <= 0) or not np.isfinite(median).all():
        raise ValueError("非零距离列的中位数非正或非有限")
    features = distances / median

    def mean_square(delta):

        accum = np.zeros(len(delta), dtype=np.float64)
        for column in range(delta.shape[1]):
            accum += delta[:, column] ** 2
        return accum / delta.shape[1]

    feature_mean = np.zeros(features.shape[1], dtype=np.float64)
    for frame in features:
        feature_mean += frame
    feature_mean /= len(features)
    selected = np.zeros(len(features), dtype=bool)
    current = int(np.argmin(mean_square(features - feature_mean)))
    closest = np.full(len(features), np.inf)
    for _ in range(main_size):
        selected[current] = True
        closest = np.minimum(closest, mean_square(features - features[current]))
        closest[selected] = -np.inf
        current = int(np.argmax(closest))
    return np.flatnonzero(selected), np.flatnonzero(~selected)


def read_xyz_geometry(path):

    from ase.data import atomic_numbers

    numbers, frames = None, []
    with Path(path).open(encoding="utf-8") as handle:
        while line := handle.readline():
            if not line.strip():
                continue
            n_atoms = int(line)
            if not handle.readline():
                raise ValueError("XYZ 缺少注释行")
            elements, xyz = [], []
            for _ in range(n_atoms):
                values = handle.readline().split()
                if len(values) < 4:
                    raise ValueError("XYZ 帧不完整")
                elements.append(atomic_numbers[values[0]])
                xyz.append([float(value) for value in values[1:4]])
            if numbers is None:
                numbers = np.array(elements, dtype=int)
            elif not np.array_equal(numbers, elements):
                raise ValueError("XYZ 帧间原子数或元素顺序不一致")
            frames.append(xyz)
    xyz = np.asarray(frames, dtype=np.float64)
    if not len(frames) or not np.isfinite(xyz).all():
        raise ValueError("XYZ 几何为空或非有限")
    return numbers, xyz


def _write_xyz(path, indices, numbers, coords, energies, forces, origin):
    from ase.data import chemical_symbols

    with Path(path).open("w", encoding="utf-8") as handle:
        for index in indices:
            handle.write(f"{len(numbers)}\nProperties=species:S:1:pos:R:3:REF_forces:R:3 "
                         f"REF_energy={energies[index] - origin:.17g} config_type=Default pbc=\"F F F\"\n")
            for number, xyz, force in zip(numbers, coords[index], forces[index]):
                values = " ".join(f"{value:.17g}" for value in [*xyz, *force])
                handle.write(f"{chemical_symbols[number]} {values}\n")


def _save_dataset(output_dir, molecule, numbers, coordinates, energies, forces, splits, calibration,
                  source, blocks=None, *, seed=ROOT_SEED):
    output = Path(output_dir)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("输入目录非空；不得覆盖已冻结划分")
    selected = np.concatenate(list(splits.values()))
    for values in (coordinates[selected], energies[selected], forces[splits["train"]], forces[splits["valid"]]):
        if not np.isfinite(values).all():
            raise ValueError("训练/评价输入包含非有限数")
    if len(np.unique(coordinates[selected].reshape(len(selected), -1), axis=0)) != len(selected):
        raise ValueError("跨角色存在完全重复几何；停止，不替换帧")
    origin = float(np.mean(energies[splits["train"]]))
    force_rms = float(np.sqrt(np.mean(forces[splits["train"]] ** 2)))
    if force_rms <= 0:
        raise ValueError("训练力 RMS 非正")
    output.mkdir(parents=True, exist_ok=True)
    for role in ("train", "valid"):
        _write_xyz(output / f"{role}.extxyz", splits[role], numbers, coordinates, energies, forces, origin)
    frame_offset = source.get("test_frame_id_offset", 0)
    np.savez_compressed(output / "pools.npz", numbers=numbers,
                        main_coords=coordinates[splits["main"]], outer_coords=coordinates[splits["outer"]],
                        main_frame_ids=splits["main"] - frame_offset,
                        outer_frame_ids=splits["outer"] - frame_offset)
    np.savez_compressed(output / "split_indices.npz", **splits, calibration_positions=calibration)
    n, size = len(calibration), len(splits["main"])
    main_frame_ids = splits["main"] - frame_offset
    outer_frame_ids = splits["outer"] - frame_offset
    label_identity = dict(molecule=np.array(molecule), energy_origin_ev=origin,
                          main_frame_ids=main_frame_ids, sampling_design=np.array("srswor"),
                          calibration_seed=np.array(seed),
                          source_identity=np.array(json.dumps(source, ensure_ascii=False, sort_keys=True)))
    np.savez_compressed(output / "calibration.npz", main_positions=calibration,
                        energy_ev=energies[splits["main"]][calibration] - origin,
                        population_size=size, pi1=n / size, pi2=n * (n - 1) / (size * (size - 1)),
                        calibration_frame_ids=main_frame_ids[calibration], **label_identity)
    np.savez_compressed(output / "sealed_labels.npz", main_energy_ev=energies[splits["main"]] - origin,
                        outer_energy_ev=energies[splits["outer"]] - origin,
                        outer_frame_ids=outer_frame_ids, calibration_positions=calibration, **label_identity)
    manifest = dict(molecule=molecule, role="development" if molecule == "ethanol" else "formal_mechanism",
                    atoms=len(numbers), atomic_numbers=numbers.tolist(), source=source,
                    sizes={role: len(rows) for role, rows in splits.items()}, blocks=blocks,
                    training_energy_origin_ev=origin, training_per_atom_energy_origin_ev=origin / len(numbers),
                    training_energy_variance_ev2=float(np.var(energies[splits["train"]])),
                    training_force_rms_ev_per_angstrom=force_rms,
                    calibration_size=n, pi1=n / size, pi2=n * (n - 1) / (size * (size - 1)),
                    energy_unit="eV", force_unit="eV/angstrom", split_seed=seed,
                    temporal_independence_claim=False,
                    label_access_order=["几何与 ref/fit 输出", "零 HF 预测冻结", "calibration.npz",
                                        "校准预测冻结", "sealed_labels.npz 与 test 输出", "outer 评价"])
    write_json(output / "manifest.json", manifest)
    return manifest


def prepare_rmd17(raw_path, output_dir, molecule, *, seed=ROOT_SEED):
    from ase.units import kcal, mol

    if molecule not in ("ethanol", "aspirin"):
        raise ValueError("rMD17 正式配置仅包含 ethanol/aspirin")
    raw_path = Path(raw_path).resolve()
    with np.load(raw_path, allow_pickle=False) as raw:
        splits, blocks, calibration = rmd17_splits(raw["old_indices"], seed=seed)
        expected = 55 if molecule == "ethanol" else 21
        if sum(map(len, blocks.values())) != expected:
            raise ValueError("完整时间块数与冻结数据版本不一致")
        numbers = raw["nuclear_charges"].astype(int)
        return _save_dataset(output_dir, molecule, numbers, raw["coords"],
                             raw["energies"].reshape(-1) * (kcal / mol), raw["forces"] * (kcal / mol),
                             splits, calibration,
                             dict(path=str(raw_path), dataset="rMD17 v4", reference="PBE/def2-SVP",
                                  bytes=raw_path.stat().st_size), blocks, seed=seed)


def prepare_3bpa(train_path, test_path, output_dir, *, seed=ROOT_SEED):
    from ase.io import read

    train_path, test_path = Path(train_path).resolve(), Path(test_path).resolve()
    numbers, test_xyz = read_xyz_geometry(test_path)
    if len(test_xyz) != 1669:
        raise ValueError("3BPA 300 K 测试帧数不为冻结的 1669，需核实数据版本")
    main, outer = geometric_split_3bpa(numbers, test_xyz)
    train_atoms = read(train_path, index=":")
    if len(train_atoms) != 500 or any(not np.array_equal(a.numbers, numbers) for a in train_atoms):
        raise ValueError("3BPA 训练帧数/原子序与冻结输入不一致")

    test_atoms = read(test_path, index=":")
    if len(test_atoms) != len(test_xyz) or any(not np.array_equal(a.numbers, numbers) for a in test_atoms):
        raise ValueError("3BPA 测试标签与几何顺序不一致")
    rng = np.random.default_rng(seed)
    permutation = rng.permutation(500)
    splits = dict(train=np.sort(permutation[:450]), valid=np.sort(permutation[450:]),
                  main=500 + main, outer=500 + outer)
    calibration = np.sort(rng.choice(1000, 256, replace=False))
    atoms = train_atoms + test_atoms
    return _save_dataset(output_dir, "3bpa", numbers, np.array([a.positions for a in atoms]),
                         np.array([a.get_potential_energy() for a in atoms]),
                         np.array([a.get_forces() for a in atoms]), splits, calibration,
                         dict(train_path=str(train_path), test_path=str(test_path), dataset="BOTNet 3BPA 300 K",
                              reference="ωB97X", geometry_rule="heavy-pair-distance farthest point",
                              test_frame_id_offset=500), seed=seed)
