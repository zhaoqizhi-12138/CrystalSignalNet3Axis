# CrystalSignalNet3Axis

Graph-free prediction of crystal formation energies from three-axis coordinate
signals. A companion code repository for the manuscript *Graph-free prediction
of crystal formation energies with three-axis coordinate signals*.

The model encodes the fractional coordinates of a crystal as three independent
one-dimensional signals (one per axis), pools atomic element features with an
attention readout and a global structural descriptor, and combines all three
branches in a small MLP. It runs on fixed-size dense tensors, so structures with
different site counts batch together.

```
signals [10 x 20 x 3]  --> three 1-D CNN encoders --> 128  --+
atom features [200x92] --> MLP + softmax attention --> 128  --+--> 384 -> 256 -> 128 -> 1
global features [256]  --> MLP                     --> 128  --+          formation energy (eV/atom)
```

## What is in this repository

| Path | Contents |
|---|---|
| `csignal/model.py` | `CrystalSignalNet3Axis` (477,474 parameters) and `load_model` |
| `csignal/features.py` | Structure -> three input tensors (signal, atom, global) |
| `csignal/data.py` | Raw matbench `*.json.gz` -> LMDB tensor cache -> 60/20/20 loaders |
| `csignal/train.py` | Training protocol (Adam, MSE, 200 epochs, ReduceLROnPlateau), metrics, saving |
| `csignal/predict.py` | `predict_matbench` / `predict_structures`: data in, energies out |
| `csignal/assets/atom_init.json` | 92-dimensional CGCNN element features |
| `checkpoints/` | Trained checkpoint (`CrystalSignalNet3Axis_mae0.078723.pth`) |
| `data/splits/test_split.csv` | Test partition used for the reported test MAE |
| `scripts/` | Command-line entry points |
| `docs/` | Data dictionary for the manuscript tables |

## Install

```bash
pip install -r requirements.txt
```

Python 3.9 with torch 2.8.0, pymatgen and lmdb is what the reported runs used.

## Quick start: data -> formation energies

Point the predictor at the raw matbench task file; it handles structure parsing,
feature construction and batching.

```python
from csignal import predict_matbench

preds = predict_matbench("matbench_mp_e_form.json.gz", limit=5)
for p in preds:
    print(p.id, round(p.prediction, 4), "eV/atom")
```

Or from the command line:

```bash
python scripts/predict_matbench.py --input matbench_mp_e_form.json.gz --output preds.csv
```

The only input is the raw `*.json.gz` file distributed by
[matbench](https://matbench.materialsproject.org/) (`matbench_mp_e_form.json.gz`
for the formation-energy task; the same file format covers
`matbench_perovskites`). The model expects a structure, the target column is
optional, and the output has one formation energy per structure in eV/atom.

## Data preparation

```python
from csignal import build_tensor_lmdb, make_loaders

lmdb_path = build_tensor_lmdb("matbench_mp_e_form.json.gz", "cache")
dataset, train_loader, val_loader, test_loader = make_loaders(lmdb_path)
```

The 60/20/20 split uses a NumPy permutation with seed 922: 79,651 training,
26,550 validation and 26,551 test structures. Equivalent code is in
`data.py::make_split`, and the exact test partition is stored in
`data/splits/test_split.csv`.

## Training

```bash
python scripts/train.py --matbench matbench_mp_e_form.json.gz --out checkpoints
```

This runs Adam with MSE loss, batch size 256, 200 epochs, learning rate 1e-3 and
`ReduceLROnPlateau` on validation MSE (factor 0.5, patience 20, minimum 1e-6).
Checkpoint selection uses the lowest validation MAE.

## Evaluation

```bash
python scripts/evaluate.py --matbench matbench_mp_e_form.json.gz \
    --checkpoint checkpoints/CrystalSignalNet3Axis_mae0.078723.pth
```

Reported values on the 60/20/20 test partition (26,551 structures) for the
released checkpoint: MAE 0.0787 eV/atom, RMSE 0.1481 eV/atom, R² 0.9838.

## Notes on reproducing the published tensors

Two preprocessing details affect exact reproduction of the cached tensors:

1. Structures were parsed from CIF files written out of the matbench table, so
   coordinates carry CIF text precision. `structure_to_tensors` applies a CIF
   write/read cycle by default (`cif_roundtrip_input=True`) to match.
2. When an element occupies more than 20 sites, the pair-distance statistic uses
   a random subsample of 20 sites per element. The original cache drew this
   subsample without a seed; `build_tensor_lmdb(..., seed=...)` fixes it if
   deterministic regeneration is needed.

The dataset itself is not included in this repository; download the matbench
`*.json.gz` files from matbench.materialsproject.org.

## Citation

If you use this code, please cite the manuscript (details to be added on
publication).

## License

MIT (see `LICENSE`).
