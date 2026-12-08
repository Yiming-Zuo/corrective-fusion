from .coordinates import MolecularDomain
from .psi4 import Psi4Config, Psi4Energy, ensure_single_dft_engine
from .pyscf_gpu import GPU4PySCFConfig, GPU4PySCFEnergy


def build_hf_backend(domain, hf_config, output_dir, **kwargs):
    cfg = dict(hf_config)
    backend = cfg.pop("backend", "psi4")
    if backend == "psi4":
        return Psi4Energy(domain, cfg, output_dir, **kwargs)
    if backend == "gpu4pyscf":
        return GPU4PySCFEnergy(domain, cfg, output_dir, **kwargs)
    raise ValueError(f"未知 DFT 后端：{backend}")


__all__ = [
    "MolecularDomain",
    "Psi4Config",
    "Psi4Energy",
    "GPU4PySCFConfig",
    "GPU4PySCFEnergy",
    "ensure_single_dft_engine",
    "build_hf_backend",
]
