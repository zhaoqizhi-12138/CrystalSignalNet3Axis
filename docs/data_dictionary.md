# Data dictionary

Files shipped in `data/` and the fields they contain.

## `data/splits/`

| File | Columns | Notes |
|---|---|---|
| `train_split.csv` | `cif_id,target` | 79,651 structures, permutation seed 922 |
| `val_split.csv` | `cif_id,target` | 26,550 structures |
| `test_split.csv` | `cif_id,target` | 26,551 structures, the 60/20/20 test partition |

`cif_id` is the matbench structure index written as `mat_<n>`; `target` is
`e_form` in eV/atom.

## `data/manuscript/`

| File | Contents |
|---|---|
| `test_predictions_matbench_mp_e_form.csv` | 26,551 rows: `cif_id`, `n_atoms`, `target`, `prediction`, `error` (prediction − target, eV/atom) |
| `branch_masking_report.json` | Branch-masking ablation behind Table 2 (masked-branch MAE, L₁-norm shares) |
| `attention_gradient_report.json` | Element attention and coordinate-gradient summaries behind Figure 6 |
| `element_attention.csv` | 73 element labels: mean and std of the softmax attention weight, row count |

Test-set metrics for the released checkpoint on `test_split.csv`: MAE 0.078723,
RMSE 0.148132, R² 0.983816 eV/atom.

## Input tensors expected by the network

| Tensor | Shape | Contents |
|---|---|---|
| `signals` | 10 × 20 × 3 | fractional coordinate of the j-th site of element row e on each axis; unpadded rows are zero |
| `atom_features` | 200 × 92 | CGCNN `atom_init.json` vector per occupied site, zero-padded to 200 rows |
| `global_features` | 256 | pair-distance statistics (5 per element pair, d ≤ 8 Å), coordinate-sequence comparisons (3 per axis per pair), 10 element counts, 7 lattice parameters, zero-padded/truncated to 256 |
