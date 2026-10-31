# Corrective Fusion

Research code for **Corrective Fusion of Low-Quality Foundation Model Views for Free Energy Estimation**.

**A weaker model can be a stronger guide.**
Corrective Fusion turns low-quality foundation-model views into sampling directions. Scarce high-fidelity evidence decides which to trust.

## Installation

Python 3.11 or 3.12 is required.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Alternatively, run `conda env create -f environment.yml`. `requirements.txt` lists the runtime dependencies explicitly and installs this package. Optional dependency groups are also available in `pyproject.toml`.

Psi4 and xTB run in separate environments:

```bash
conda env create -f environments/psi4.yml
conda env create -f environments/xtb.yml
export PSI4_PYTHON=/path/to/psi4-environment/bin/python
export XTB_EXECUTABLE=/path/to/xtb-environment/bin/xtb
```

Training uses float64 on CPU or CUDA. Executable and checkpoint paths are supplied locally; the repository does not depend on a particular machine or another project directory.

## Data and pretrained models

Configure the original data paths in `configs/ethanol.json`, `configs/aspirin.json`, and `configs/3bpa.json`:

- rMD17 version 4: ethanol and aspirin NPZ files, including original frame indices.
- [3BPA](https://github.com/davkovacs/BOTNet-datasets/tree/29e6d467317e4b5967b7ea5cbee54de953fa0d45/dataset_3BPA): original 300 K training and test XYZ files.

The physical experiments use MDEA for development and 1,2-BDO, MMEA, MMP and DEG for confirmation. Commands accept these names; the corresponding data identifiers are D0 and F1–F4.

Set pretrained model paths in `configs/physical.json`:

- [MACE-OFF](https://github.com/ACEsuit/mace-off): OFF23 medium and large, and OFF24 medium.
- [AIMNet2](https://github.com/isayevlab/AIMNet2): four original ωB97M-D3 JIT members, loaded through the pinned AIMNetCentral adapter.

Raw data, checkpoints and generated outputs are excluded from version control. A single AIMNet2 member or a different-format release does not replace the four-member ensemble.

## Configuration

Task files in `configs/` expose data paths, model paths, device and seed. Algorithm defaults are bundled in `src/corrective_fusion/defaults/`; nested settings can be overridden in a task file.

The `root` directory supports `~`, `$VARIABLE` and `${VARIABLE}` expansion. Relative roots are resolved from the configuration file's directory; input paths are then resolved from that root. Undefined environment variables produce an explicit error.

The default seed is `1024`. Changing it creates a new split or run. Resume with the same data and configuration. Inference calibration constants are separate from the run seed.

```bash
corrective-fusion doctor configs/physical.json
corrective-fusion training-jobs configs/aspirin.json
```

These commands inspect inputs or list jobs without starting training or DFT.

## Mechanism experiments

Prepare a dataset and train a replica:

```bash
python preprocess.py configs/aspirin.json
python train.py configs/aspirin.json --job-index 0
python train.py configs/aspirin.json --job-index 0 --resume
```

Task indices start at 0; negative and out-of-range values are rejected before training starts. Use `--all` for the full job list. Reference, fit and test roles use independent random streams; widths within a replica share paired streams. Training uses a 3,000-epoch limit, with `--extend` allowing up to 6,000 when the stopping rule has not been met.

After the required replicas have matured:

```bash
corrective-fusion predict-mechanism configs/aspirin.json --role ref
corrective-fusion predict-mechanism configs/aspirin.json --role fit
corrective-fusion predict-mechanism configs/3bpa.json --role ref
corrective-fusion predict-mechanism configs/3bpa.json --role fit
corrective-fusion mechanism-pivot --config configs/aspirin.json configs/3bpa.json
corrective-fusion mechanism-fit --config configs/aspirin.json configs/3bpa.json
corrective-fusion mechanism-calibrate --config configs/aspirin.json configs/3bpa.json
corrective-fusion predict-mechanism configs/aspirin.json --role test
corrective-fusion predict-mechanism configs/3bpa.json --role test
corrective-fusion mechanism-confirm --config configs/aspirin.json configs/3bpa.json
```

## Molecular sampling and evaluation

For 1,2-BDO:

```bash
corrective-fusion prepare-physical "1,2-BDO" --output data/prepared/F1 --xtb "$XTB_EXECUTABLE"
corrective-fusion train-flow configs/physical.json --molecule "1,2-BDO" --output outputs/flows/F1
python evaluate.py configs/physical.json --molecule "1,2-BDO" --output outputs/physical
corrective-fusion summarize configs/physical.json --input outputs/physical/panel-results.json
```

Use `configs/development.json` with `--molecule MDEA` for development. Omit `--molecule` to evaluate the full confirmation panel. Add `--resume` to continue a compatible run.

## Example and tests

```bash
corrective-fusion demo --config configs/example.json --output outputs/example
pip install -e '.[test]'
python -m pytest -q
```

## Structure

```text
configs/                    task configurations
src/corrective_fusion/      implementation and algorithm defaults
tests/                      mathematical and workflow tests
environments/               external quantum-chemistry environments
preprocess.py               data preparation
train.py                    neural-potential training
evaluate.py                 molecular workflow
```

## Acknowledgements

This implementation uses [MACE](https://github.com/ACEsuit/mace), [normflows](https://github.com/VincentStimper/normalizing-flows), [FAB](https://github.com/lollcat/fab-torch), [AIMNetCentral](https://github.com/isayevlab/aimnetcentral), and internal-coordinate code from [boltzmann-generators](https://github.com/VincentStimper/boltzmann-generators). Licenses for adapted source files are retained alongside those files.

## License

[MIT License](LICENSE) - Use this however you want. Make it your own.
