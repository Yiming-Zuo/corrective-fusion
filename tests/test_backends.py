import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch

from corrective_fusion.backends.coordinates import MolecularDomain, build_zmatrix, certify_interior_boxes, points_in_box
from corrective_fusion.backends.potentials import AIMNet2Mean, MACEPotential
from corrective_fusion.backends.psi4 import HFCalculationError, HFEnvironmentError, Psi4Config, Psi4Energy, classify_failure, qcschema_input


def injected_preflight(config, contracts, folder):
    assert len(contracts) == 4 and folder.is_dir()
    return {"success": True, "psi4_version": config.version, "HF_calls": 0,
            "purpose": "test_fixture_without_Psi4"}


def ammonia_record():
    xyz = np.array([[0., 0., .3], [.95, 0., 0.], [-.475, .95*np.sqrt(3)/2, 0.], [-.475, -.95*np.sqrt(3)/2, 0.]])
    numbers, bonds = [7, 1, 1, 1], [[0, 1, 1], [0, 2, 1], [0, 3, 1]]
    bases, zmat = build_zmatrix(numbers, bonds, xyz)
    return {"atomic_numbers": numbers, "symbols": ["N", "H", "H", "H"], "bonds": bonds,
            "reference_angstrom": xyz.tolist(), "base_atoms": bases, "z_matrix": zmat,
            "atom_maps": [1, 2, 3, 4], "covalent_radii_angstrom": [.71, .31, .31, .31],
            "main_torsion_indices": [1, 0, 2, 3], "carbon_stereocenters": [],
            "charge": 0, "multiplicity": 1}


def test_coordinates_full_roundtrip_and_physical_jacobian():
    domain = MolecularDomain(ammonia_record())
    assert domain.dimension == 6
    rng = np.random.default_rng(18)
    y = domain.reference_y + rng.normal(0, .01, (8, domain.dimension))
    roundtrip = domain.from_cartesian(domain.to_cartesian(y))
    delta = roundtrip - y
    delta[:, domain.periodic] = (delta[:, domain.periodic] + np.pi) % (2 * np.pi) - np.pi
    assert np.max(np.abs(delta)) < 1e-12
    yt = torch.tensor(y[:1], dtype=torch.float64, requires_grad=True)
    xyz = domain.to_cartesian_torch(yt)
    bases = domain.bases
    columns = [3*bases[1], 3*bases[2], 3*bases[2]+1]
    columns += [3*i+j for i, _ in domain.z_matrix for j in range(3)]
    jac = torch.autograd.functional.jacobian(lambda q: domain.to_cartesian_torch(q[None]).reshape(-1)[columns], yt[0])
    reduced = torch.linalg.slogdet(jac)[1]
    orbit = 2*torch.log(yt[0, 0]) + torch.log(yt[0, 1]) + torch.log(torch.sin(yt[0, 2]))
    assert torch.allclose(reduced + orbit, domain.log_jacobian_torch(yt)[0], atol=1e-11)
    assert np.allclose(domain.log_jacobian(y[:1]), domain.log_jacobian_torch(yt).detach().numpy())
    assert xyz.requires_grad


def test_nitrogen_inversion_and_planar_neighborhood_are_retained():
    record = ammonia_record()
    domain = MolecularDomain(record)
    xyz = np.repeat(np.asarray(record["reference_angstrom"])[None], 3, axis=0)
    xyz[:, 0, 2] = [-.3, 0., .3]
    assert domain.valid_cartesian(xyz).all()
    assert domain.valid(domain.from_cartesian(xyz)).all()
    broken = domain.reference_y[None].copy()
    broken[0, 0] = .1
    assert not domain.valid(broken)[0]
    record["carbon_stereocenters"] = [{"center": 0, "neighbors": [0, 1, 2, 3], "sign": 1}]
    with pytest.raises(ValueError, match="氮"):
        MolecularDomain(record)


def test_carbon_stereo_reflection_rejected():
    xyz = np.array([[0.,0.,0.], [1.,1.,1.], [1.,-1.,-1.], [-1.,1.,-1.], [-1.,-1.,1.]]) / np.sqrt(3)
    numbers = [6, 1, 1, 1, 1]
    bonds = [[0, i, 1] for i in range(1, 5)]
    bases, zmat = build_zmatrix(numbers, bonds, xyz)
    neighbors = [1, 2, 3, 4]
    sign = int(np.sign(np.linalg.det(np.stack([xyz[i] - xyz[4] for i in [1, 2, 3]]))))
    record = {"atomic_numbers": numbers, "symbols": ["C", "H", "H", "H", "H"], "bonds": bonds,
              "reference_angstrom": xyz.tolist(), "base_atoms": bases, "z_matrix": zmat,
              "atom_maps": [1,2,3,4,5], "covalent_radii_angstrom": [.76,.31,.31,.31,.31],
              "main_torsion_indices": [1,0,2,3],
              "carbon_stereocenters": [{"center": 0, "neighbors": neighbors, "sign": sign}]}
    domain = MolecularDomain(record)
    mirrored = xyz.copy()
    mirrored[:, 2] *= -1
    assert domain.valid_cartesian(xyz[None])[0]
    assert not domain.valid_cartesian(mirrored[None])[0]


def test_fixed_dft_level_and_retry_sequence():
    domain = MolecularDomain(ammonia_record())
    inputs = [qcschema_input(domain.symbols, domain.reference, i) for i in range(4)]
    assert len({json.dumps(i["model"]) for i in inputs}) == 1
    assert all(i["keywords"]["scf__e_convergence"] == 1e-9 for i in inputs)
    assert all(i["keywords"]["wcombine"] is False for i in inputs)
    assert inputs[0]["keywords"]["scf__guess"] != inputs[1]["keywords"]["scf__guess"]
    assert inputs[2]["keywords"]["scf__maxiter"] > inputs[1]["keywords"]["scf__maxiter"]
    assert inputs[3]["keywords"]["scf__soscf"]


def test_hf_failure_charged_and_resume_does_not_replace_point(tmp_path, monkeypatch):
    domain = MolecularDomain(ammonia_record())
    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)
        output = Path(command[command.index("--output") + 1])
        output.write_text(json.dumps({"success": False, "error": "test SCF failure", "cpu_seconds": .02,
                                      "failure_kind": "retryable_scf", "scf_started": True}))
        return subprocess.CompletedProcess(command, 1)

    monkeypatch.setattr(subprocess, "run", fake_run)
    backend = Psi4Energy(domain, Psi4Config(sys.executable, workers=1), tmp_path, preflight_backend=injected_preflight)
    with pytest.raises(HFCalculationError) as error:
        backend.evaluate_with_cost(domain.reference[None], ["cal-0001"])
    assert len(calls) == 4
    assert error.value.report["hf_calls"] == 4
    assert error.value.report["failed_queries"] == 1
    with pytest.raises(HFCalculationError):
        backend.evaluate_with_cost(domain.reference[None], ["cal-0001"])
    assert len(calls) == 4
    assert backend.last_report["executed_calls"] == 0
    assert not list(tmp_path.rglob("process.log"))
    altered = domain.reference.copy()
    altered[1, 0] += .01
    with pytest.raises(ValueError, match="恢复输入改变"):
        backend.evaluate_with_cost(altered[None], ["cal-0001"])


def test_hf_alternate_guess_success_and_cost(tmp_path, monkeypatch):
    domain = MolecularDomain(ammonia_record())
    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)
        output = Path(command[command.index("--output") + 1])
        output.write_text(json.dumps({"success": len(calls) == 2, "energy_hartree": -56., "cpu_seconds": .01,
                                      "failure_kind": "retryable_scf", "scf_started": True}))
        return subprocess.CompletedProcess(command, 0 if len(calls) == 2 else 1)

    monkeypatch.setattr(subprocess, "run", fake_run)
    backend = Psi4Energy(domain, Psi4Config(sys.executable, workers=1), tmp_path, preflight_backend=injected_preflight)
    energies, report = backend.evaluate_with_cost(domain.reference[None], ["validation-0001"])
    assert energies[0] < -30000 and report["hf_calls"] == 2
    assert report["queries"][0]["retries"] == 1
    assert np.isclose(report["cpu_seconds"], .02)


def test_default_hf_preflight_is_fatal_before_any_geometry_and_uses_run_cwd(tmp_path, monkeypatch):
    domain = MolecularDomain(ammonia_record())
    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)
        assert "--preflight" in command and "--worker" not in command
        assert Path(kwargs["cwd"]).is_relative_to(tmp_path)
        output = Path(command[command.index("--output") + 1])
        output.write_text(json.dumps({"success": False, "failure_kind": "fatal_environment", "HF_calls": 0,
                                      "error": "ModuleNotFoundError: No module named psi4"}))
        return subprocess.CompletedProcess(command, 2)

    monkeypatch.setattr(subprocess, "run", fake_run)
    with pytest.raises(HFEnvironmentError) as error:
        Psi4Energy(domain, Psi4Config(sys.executable, workers=1), tmp_path)
    assert len(calls) == 1
    assert error.value.report["hf_calls"] == 0
    assert "ModuleNotFoundError" in error.value.report["preflight"]["error"]
    assert not list(tmp_path.glob("query-*"))


def test_runtime_fatal_worker_stops_retry_sequence_and_queued_points(tmp_path, monkeypatch):
    domain = MolecularDomain(ammonia_record())
    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)
        output = Path(command[command.index("--output") + 1])
        output.write_text(json.dumps({"success": False, "failure_kind": "fatal_environment", "scf_started": False,
                                      "error": "Psi4 version changed", "cpu_seconds": .01}))
        return subprocess.CompletedProcess(command, 1)

    monkeypatch.setattr(subprocess, "run", fake_run)
    backend = Psi4Energy(domain, Psi4Config(sys.executable, workers=1), tmp_path, preflight_backend=injected_preflight)
    with pytest.raises(HFEnvironmentError) as error:
        backend.evaluate_with_cost(np.repeat(domain.reference[None], 3, axis=0), ["a", "b", "c"])
    assert len(calls) == 1
    assert error.value.report["scf_calls"] == 0
    assert error.value.report["hf_calls"] == 1
    assert error.value.report["not_started_queries"] == 2
    assert not (tmp_path / "a" / "attempt-1").exists()
    with pytest.raises(HFEnvironmentError):
        backend.evaluate(domain.reference[None])
    assert len(calls) == 1


def test_scf_numeric_and_environment_failures_remain_distinct():
    assert classify_failure("SCFConvergenceError", "Could not converge SCF") == "retryable_scf"
    assert classify_failure("RuntimeError", "DIIS matrix error") == "retryable_scf"
    assert classify_failure("ModuleNotFoundError", "psi4") == "fatal_environment"
    assert classify_failure("ValidationError", "unknown keyword") == "fatal_environment"
    assert classify_failure("RuntimeError", "unknown failure") == "fatal_worker"


def test_model_aliases_do_not_download(tmp_path):
    with pytest.raises(FileNotFoundError):
        MACEPotential(tmp_path / "absent.model", [1])
    with pytest.raises(ValueError, match="四个成员"):
        AIMNet2Mean(["aimnet2"], [1])


def test_aimnet_pinned_legacy_api_and_new_explicit_api(monkeypatch):
    from corrective_fusion.backends.potentials import _load_aimnet_legacy
    calls = []

    class Model:
        def eval(self):
            return self
        def to(self, device):
            calls.append(("to", device))
            return self

    def explicit_load(path, map_location):
        calls.append(("jit", path, map_location))
        return Model()

    class PinnedCalculator:
        def __init__(self, model):
            assert isinstance(model, Model)
            self.model = model
            self.device = "cuda"

    class NewCalculator:
        @staticmethod
        def from_legacy_jit(path, device):
            calls.append(("new", path, device))
            return "explicit calculator"

    monkeypatch.setattr(torch.jit, "load", explicit_load)
    pinned = _load_aimnet_legacy(PinnedCalculator, Path("member0.jpt"), "cpu")
    assert pinned.device == "cpu" and calls[0] == ("jit", "member0.jpt", "cpu")
    assert _load_aimnet_legacy(NewCalculator, Path("member1.jpt"), "cpu") == "explicit calculator"
    assert calls[-1] == ("new", "member1.jpt", "cpu")


def test_source_order_matches_dictionary(monkeypatch):
    import corrective_fusion.backends.potentials as potentials

    class FakeSource:
        def __init__(self, path, numbers, device="cpu", name="aimnet2-mean"):
            self.name = name
            self.events = []
        def evaluate(self, xyz):
            return np.full(len(xyz), {"off23-large": 0, "off23-medium": 1,
                                      "original-wb97m-d3": 2, "off24-medium": 3}[self.name])

    monkeypatch.setattr(potentials, "MACEPotential", FakeSource)
    monkeypatch.setattr(potentials, "AIMNet2Mean", FakeSource)
    manifest = {"off23-large": {"release":"MACE-OFF23","size":"large","path":"l"},
                "off23-medium": {"release":"MACE-OFF23","size":"medium","path":"m"},
                "off24-medium": {"release":"MACE-OFF24","size":"medium","path":"m24"},
                "aimnet2-mean": {"release":"original-wb97m-d3","paths":["a","b","c","d"]}}
    panel = potentials.SourcePanel(manifest, [1])
    assert np.array_equal(panel.evaluate(np.zeros((2,1,3))), [[0,1,2,3],[0,1,2,3]])
    assert panel.by_name("off24-medium").name == "off24-medium"


def test_strict_interior_box_uses_full_interval_constraints():
    xyz = np.array([[-.3, .92, 0.], [0., 0., 0.], [1.45, 0., 0.], [1.75, -.5, .77]])
    bonds = [[0,1,1], [1,2,1], [2,3,1]]
    bases, zmat = build_zmatrix([1,8,8,1], bonds, xyz)
    domain = MolecularDomain({"symbols": ["H","O","O","H"], "atomic_numbers": [1,8,8,1],
        "atom_maps": [1,2,3,4], "reference_angstrom": xyz.tolist(), "bonds": bonds,
        "base_atoms": bases, "z_matrix": zmat, "covalent_radii_angstrom": [.31,.66,.66,.31],
        "main_torsion_indices": [0,1,2,3], "carbon_stereocenters": []})
    seeds = np.repeat(domain.reference_y[None], 17, axis=0)
    seeds[:, domain.dihedral_indices[0]] = np.linspace(-3, 3, 17)
    certificate = certify_interior_boxes(domain, seeds)
    assert certificate["status"] == "certified"
    assert max(certificate["bisections"]) <= 52
    assert min(certificate["volumes"]) > 0
    rng = np.random.default_rng(25)
    for region, bounds in enumerate(domain.interior_boxes):
        points = rng.uniform(bounds[:,0], bounds[:,1], (20, domain.dimension))
        assert domain.valid(points).all() and (domain.region(points) == region).all()
        assert points_in_box(points, bounds).all()
    assert certify_interior_boxes(domain, seeds[:1])["status"] == "unresolved"


def test_preparation_preserves_all_formal_identities_and_mapping(tmp_path):
    pytest.importorskip("rdkit")
    from corrective_fusion.backends.prepare import MOLECULES, prepare_conformers, read_xyz

    for molecule, (_, key, torsion) in MOLECULES.items():
        identity = prepare_conformers(molecule, tmp_path / molecule, count=1)
        assert identity["inchikey"] == key
        assert identity["main_torsion_indices"] == torsion
        assert identity["atom_maps"] == list(range(1, len(identity["symbols"])+1))
        assert identity["HF_permitted"] is False
        xyz = read_xyz(tmp_path / molecule / "conf-000.xyz", identity["symbols"])
        bases, zmat = build_zmatrix(identity["atomic_numbers"], identity["bonds"], xyz)
        assert len(zmat) == len(identity["symbols"])-3
        assert sorted(bases + [i for i,_ in zmat]) == list(range(len(identity["symbols"])))
        assert prepare_conformers(molecule, tmp_path / molecule, count=1) == identity


@pytest.mark.parametrize("success", [True, False])
def test_xtb_preparation_preserves_results_without_text_logs(tmp_path, monkeypatch, success):
    from corrective_fusion.backends.prepare import optimize_xtb

    (tmp_path / "identity.json").write_text(json.dumps({"symbols": ["H"], "conformer_count": 1}))
    geometry = "1\ninterface fixture\nH 0 0 0\n"
    (tmp_path / "conf-000.xyz").write_text(geometry)
    calls = []

    def fake_run(command, **kwargs):
        if command[-1] == "--version":
            return subprocess.CompletedProcess(command, 0, "xtb version 6.7.1", "")
        calls.append(command)
        kwargs["stdout"].write("TOTAL ENERGY -1.250000\n")
        if success:
            kwargs["stdout"].write("GEOMETRY OPTIMIZATION CONVERGED\n")
            (Path(kwargs["cwd"]) / "xtbopt.xyz").write_text(geometry)
        return subprocess.CompletedProcess(command, 0 if success else 1)

    monkeypatch.setattr(subprocess, "run", fake_run)
    if success:
        result = optimize_xtb(tmp_path, tmp_path / "xtb-executable")
        assert result[0]["energy_hartree"] == -1.25 and result[0]["status"] == "completed"
        assert optimize_xtb(tmp_path, tmp_path / "xtb-executable") == result
    else:
        with pytest.raises(RuntimeError, match="停止后续作业"):
            optimize_xtb(tmp_path, tmp_path / "xtb-executable")
        with pytest.raises(RuntimeError, match="不自动重试"):
            optimize_xtb(tmp_path, tmp_path / "xtb-executable")
        result = json.loads((tmp_path / "xtb/conf-000/result.json").read_text())
        assert result["status"] == "failed" and result["wall_seconds"] >= 0
    assert len(calls) == 1 and not list(tmp_path.rglob("*.log"))


def test_xtb_reference_control_singlepoint_resume_and_failure(tmp_path, monkeypatch):
    from corrective_fusion.backends.xtb import GFN2Energy, XTBFailure
    executable = tmp_path / "xtb"
    executable.write_text("test interface")
    calls = []

    def fake_run(command, **kwargs):
        if command[-1] == "--version":
            return subprocess.CompletedProcess(command,0,"xtb version 6.7.1","")
        calls.append(command)
        assert "--opt" not in command and command[command.index("--gfn")+1] == "2"
        kwargs["stdout"].write("TOTAL ENERGY -1.250000\n" if len(calls)==1 else "SCC is NOT converged\n")
        return subprocess.CompletedProcess(command,0)

    monkeypatch.setattr(subprocess,"run",fake_run)
    control = GFN2Energy(executable,[1],tmp_path/"control")
    energy, report = control.evaluate_with_cost(np.zeros((1,1,3)),["pilot-0001"])
    assert energy[0] < -700 and report["executed_calls"] == 1
    repeated, report = control.evaluate_with_cost(np.zeros((1,1,3)),["pilot-0001"])
    assert np.array_equal(repeated,energy) and report["executed_calls"] == 0
    with pytest.raises(XTBFailure) as error:
        control.evaluate_with_cost(np.zeros((1,1,3)),["bank-0001"])
    assert error.value.report["failed_queries"] == 1 and error.value.report["control_calls"] == 1
    assert not list(tmp_path.rglob("xtb.log"))


def test_valid_torch_matches_numpy_and_preserves_frozen_box():
    xyz_hooh = np.array([[-.3, .92, 0.], [0., 0., 0.], [1.45, 0., 0.], [1.75, -.5, .77]])
    bonds_hooh = [[0, 1, 1], [1, 2, 1], [2, 3, 1]]
    bases_hooh, zmat_hooh = build_zmatrix([1, 8, 8, 1], bonds_hooh, xyz_hooh)
    hooh = MolecularDomain({
        "symbols": ["H", "O", "O", "H"], "atomic_numbers": [1, 8, 8, 1],
        "atom_maps": [1, 2, 3, 4], "reference_angstrom": xyz_hooh.tolist(), "bonds": bonds_hooh,
        "base_atoms": bases_hooh, "z_matrix": zmat_hooh, "covalent_radii_angstrom": [.31, .66, .66, .31],
        "main_torsion_indices": [0, 1, 2, 3], "carbon_stereocenters": [],
    })
    nh3 = MolecularDomain(ammonia_record())
    rng = np.random.default_rng(1024)
    for domain in (nh3, hooh):
        lower0, upper0, periodic0, vol0 = domain.lower.copy(), domain.upper.copy(), domain.periodic.copy(), domain.box_volume
        y_valid = domain.reference_y + rng.normal(0.0, 0.03, (64, domain.dimension))
        y_unif = rng.uniform(domain.lower, domain.upper, (58, domain.dimension))
        y_edge = np.repeat(domain.reference_y[None], 6, axis=0)
        y_edge[0, domain.bond_indices[0]] = domain.lower[domain.bond_indices[0]] - 0.1
        y_edge[1, domain.bond_indices[0]] = domain.upper[domain.bond_indices[0]] + 0.1
        y_edge[2, domain.angle_indices[0]] = domain.lower[domain.angle_indices[0]] - 0.5
        y_edge[3, domain.angle_indices[0]] = domain.upper[domain.angle_indices[0]] + 0.5
        y_edge[4, 0] = np.nan
        y_edge[5, 0] = np.inf
        y = np.concatenate([y_valid, y_unif, y_edge], axis=0)
        y[:, domain.dihedral_indices] = (y[:, domain.dihedral_indices] + np.pi) % (2 * np.pi) - np.pi
        mask_np = domain.valid(y)
        mask_th = domain.valid_torch(torch.tensor(y, dtype=torch.float64)).numpy()
        assert np.array_equal(mask_np, mask_th)
        assert domain._transform_for("cpu") is domain._transform_for(torch.device("cpu"))
        assert np.array_equal(domain.lower, lower0) and np.array_equal(domain.upper, upper0)
        assert np.array_equal(domain.periodic, periodic0) and domain.box_volume == vol0


def test_batched_mace_and_aimnet2_chunking_costs_and_autograd(tmp_path, monkeypatch):
    import types
    import corrective_fusion.backends.potentials as potentials

    seen_compute_force = []

    class DummyMACEModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.atomic_numbers = torch.tensor([1, 8], dtype=torch.long)
            self.r_max = 5.0

        def forward(self, batch_dict, compute_force=False):
            seen_compute_force.append(bool(compute_force))
            pos = batch_dict["positions"]
            batch_vec = batch_dict["batch"]
            b = int(batch_vec.max().item()) + 1
            sq = pos.square().sum(dim=-1)
            energy = torch.zeros(b, dtype=pos.dtype, device=pos.device)
            energy.scatter_add_(0, batch_vec, 0.5 * sq)
            out = {"energy": energy}
            if compute_force:
                grad = torch.autograd.grad(energy.sum(), pos, create_graph=False)[0]
                out["forces"] = -grad
            return out

    class FakeMACECalculator:
        def __init__(self, model_paths, device="cpu", default_dtype="float64"):
            self.models = [DummyMACEModel()]
            self.energy_units_to_eV = 1.0

    import mace.calculators as mace_calculators
    monkeypatch.setattr(mace_calculators, "MACECalculator", FakeMACECalculator)

    model_file = tmp_path / "dummy.model"
    model_file.write_bytes(b"dummy")
    pot2 = MACEPotential(model_file, [8, 1, 1], device="cpu", name="dummy-mace", max_batch_size=2)
    pot16 = MACEPotential(model_file, [8, 1, 1], device="cpu", name="dummy-mace", max_batch_size=16)

    rng = np.random.default_rng(42)
    coords = rng.normal(0.0, 1.0, (5, 3, 3))
    e2, costs2 = pot2.evaluate_with_cost(coords)
    e16, _ = pot16.evaluate_with_cost(coords)
    g2 = pot2.gradient(coords)
    g16 = pot16.gradient(coords)
    expected_e = 0.5 * np.sum(coords ** 2, axis=(1, 2)) * potentials.EV_TO_KCAL_MOL
    expected_g = coords * potentials.EV_TO_KCAL_MOL
    assert np.allclose(e2, expected_e, atol=1e-12) and np.allclose(e2, e16, atol=1e-12)
    assert np.allclose(g2, expected_g, atol=1e-12) and np.allclose(g2, g16, atol=1e-12)
    assert len(costs2) == 5 and all(row["member_calls"] == 1 and row["wall_seconds"] >= 0 for row in costs2)

    seen_compute_force.clear()
    x_req = torch.tensor(coords, dtype=torch.float64, requires_grad=True)
    e_torch = pot2.energy_torch(x_req)
    g_torch = torch.autograd.grad(e_torch.sum(), x_req)[0].detach().numpy()
    assert all(seen_compute_force) and len(seen_compute_force) == 3
    assert np.allclose(e_torch.detach().numpy(), expected_e, atol=1e-12)
    assert np.allclose(g_torch, expected_g, atol=1e-12)

    seen_compute_force.clear()
    with torch.no_grad():
        e_ng = pot2.energy_torch(x_req.detach()).numpy()
    assert all(flag is False for flag in seen_compute_force) and len(seen_compute_force) == 3
    assert np.allclose(e_ng, expected_e, atol=1e-12)

    empty_e, empty_c = pot2.evaluate_with_cost(np.empty((0, 3, 3)))
    assert empty_e.shape == (0,) and empty_c == []

    # Batched AIMNet2Mean chunking, member cost accounting, and non-finite error check
    class FakeAIMNetCalc:
        def __init__(self, scale):
            self.scale = scale
            self.has_external_dftd3 = False
            self.model = torch.nn.Linear(1, 1, dtype=torch.float64)

        def __call__(self, data, forces=False):
            coord = torch.as_tensor(data["coord"], dtype=torch.float64)
            if coord.ndim == 2:
                e = self.scale * 0.5 * coord.square().sum().reshape(1)
                f = -self.scale * coord
            else:
                e = self.scale * 0.5 * coord.square().sum(dim=(1, 2))
                f = -self.scale * coord
            return {"energy": e, **({"forces": f} if forces else {})}

    fake_aimnet = types.ModuleType("aimnet")
    fake_aimnet_calc = types.ModuleType("aimnet.calculators")
    fake_aimnet_calc.AIMNet2Calculator = object
    monkeypatch.setitem(sys.modules, "aimnet", fake_aimnet)
    monkeypatch.setitem(sys.modules, "aimnet.calculators", fake_aimnet_calc)

    jpts = []
    for k in range(4):
        p = tmp_path / f"member_{k}.jpt"
        p.write_bytes(b"jpt")
        jpts.append(p)
    scales = {str(p.resolve()): float(k + 1) for k, p in enumerate(jpts)}
    monkeypatch.setattr(potentials, "_load_aimnet_legacy", lambda cls, path, device: FakeAIMNetCalc(scales[str(Path(path).resolve())]))

    aim2 = AIMNet2Mean(jpts, [8, 1, 1], device="cpu", max_batch_size=2)
    aim1 = AIMNet2Mean(jpts, [8, 1, 1], device="cpu", max_batch_size=1)
    ae2, ac2 = aim2.evaluate_with_cost(coords)
    ae1, _ = aim1.evaluate_with_cost(coords)
    ag2 = aim2.gradient(coords)
    ag1 = aim1.gradient(coords)
    assert np.allclose(ae2, ae1, atol=1e-12) and np.allclose(ag2, ag1, atol=1e-12)
    assert len(ac2) == 5 and all(row["member_calls"] == 4 and row["wall_seconds"] >= 0 for row in ac2)

    bad_coords = coords.copy()
    bad_coords[2, 0, 0] = np.nan
    with pytest.raises(FloatingPointError):
        aim2.evaluate(bad_coords)


def test_gpu4pyscf_backend_retries_caches_and_enforces_single_engine_lock(tmp_path):
    from corrective_fusion.backends import GPU4PySCFConfig, GPU4PySCFEnergy, build_hf_backend
    from corrective_fusion.backends.pyscf_gpu import gpu4pyscf_contract

    domain = MolecularDomain(ammonia_record())
    contracts = [gpu4pyscf_contract(domain.symbols, domain.reference, i) for i in range(4)]
    assert all(c["method"] == "wb97m-d3bj" and c["basis"] == "def2-tzvppd" for c in contracts)
    assert all(c["auxbasis"] == "def2-universal-jkfit" and c["grid"] == [99, 590] and c["nlc"] == "" for c in contracts)
    assert contracts[0]["init_guess"] == "minao" and contracts[1]["init_guess"] == "atom"
    assert contracts[2]["max_cycle"] == 300 and contracts[3]["soscf"] is True and contracts[3]["damp"] == 0.2
    tight_contract = gpu4pyscf_contract(domain.symbols, domain.reference, 0, tight=True)
    assert tight_contract["grid"] == [175, 974] and tight_contract["conv_tol"] == 1e-11

    def gpu_preflight(config, ctrs, folder):
        assert len(ctrs) == 4 and folder.is_dir()
        return {"success": True, "pyscf_version": config.version, "gpu4pyscf_version": "1.3.0", "HF_calls": 0}

    worker_calls = []

    def gpu_worker(config, payload, attempt, attempt_dir):
        worker_calls.append((attempt, attempt_dir.parent.name))
        if attempt == 0:
            return {"success": False, "failure_kind": "retryable_scf", "scf_started": True,
                    "error": "SCF not converged", "cpu_seconds": 0.01}
        return {"success": True, "energy_hartree": -56.0, "scf_started": True,
                "cpu_seconds": 0.02, "compute_seconds": 0.02}

    hf_dir = tmp_path / "hf"
    cfg = GPU4PySCFConfig(sys.executable, workers=2, threads=1)
    backend = GPU4PySCFEnergy(domain, cfg, hf_dir, preflight_backend=gpu_preflight, worker_backend=gpu_worker)
    second_geom = domain.reference.copy()
    second_geom[0, 2] = 0.0
    geoms = np.stack([domain.reference, second_geom], axis=0)
    energies, report = backend.evaluate_with_cost(geoms, ["ref-0001", "ref-0002"])
    assert energies.shape == (2,) and np.all(energies < -30000)
    assert report["hf_calls"] == 4 and report["executed_calls"] == 4
    assert all(q["retries"] == 1 for q in report["queries"])
    assert len(worker_calls) == 4

    cached_e, cached_report = backend.evaluate_with_cost(geoms, ["ref-0001", "ref-0002"])
    assert np.array_equal(cached_e, energies)
    assert cached_report["executed_calls"] == 0 and len(worker_calls) == 4

    altered = domain.reference.copy()
    altered[1, 0] += 0.01
    with pytest.raises(ValueError, match="恢复输入改变"):
        backend.evaluate_with_cost(altered[None], ["ref-0001"])

    # Same-directory dispatch works for matching backend/grid, and blocks cross-engine or cross-grid mixing
    dispatched = build_hf_backend(domain, {"backend": "gpu4pyscf", "python": sys.executable, "workers": 2, "threads": 1},
                                  hf_dir, preflight_backend=gpu_preflight, worker_backend=gpu_worker)
    assert isinstance(dispatched, GPU4PySCFEnergy)
    with pytest.raises(ValueError, match="禁止混用"):
        Psi4Energy(domain, Psi4Config(sys.executable, workers=1), hf_dir, preflight_backend=injected_preflight)
    with pytest.raises(ValueError, match="禁止混用"):
        GPU4PySCFEnergy(domain, GPU4PySCFConfig(sys.executable, workers=1, tight=True), hf_dir,
                        preflight_backend=gpu_preflight, worker_backend=gpu_worker)
