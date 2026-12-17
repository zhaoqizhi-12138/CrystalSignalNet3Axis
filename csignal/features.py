"""Feature construction: fractional coordinates -> the three input tensors.

The three inputs follow Section 2.2-2.3 of the manuscript:

``signals``           [10, 20, 3]   fractional coordinates of up to 20 sites per
                                    element, on up to 10 element rows, one channel
                                    per axis
``atom_features``     [200, 92]     CGCNN element feature vector per occupied site
                                    row, padded to 200 rows
``global_features``   [256]         pair-distance statistics, coordinate-sequence
                                    comparisons, element counts and lattice
                                    parameters

Everything here is a faithful port of the preprocessing used to build the cached
tensors in the paper.
"""

from __future__ import annotations

import json
import os
import warnings
from typing import Dict, Optional, Tuple

import numpy as np

MAX_ELEMENTS = 10
MAX_ATOMS = 20
MAX_TOTAL_ATOMS = 200
GLOBAL_FEA_DIM = 256
ATOM_FEA_DIM = 92
PAIR_RADIUS = 8.0
MAX_ATOMS_PER_PAIR = 20

_ASSET_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")
_ATOM_INIT = os.path.join(_ASSET_DIR, "atom_init.json")


def load_element_features(path: str = _ATOM_INIT) -> Dict[str, np.ndarray]:
    """Load the 92-dimensional CGCNN element features keyed by element symbol."""
    from pymatgen.core import Element

    with open(path, "r", encoding="utf-8") as fh:
        atom_init = json.load(fh)

    features: Dict[str, np.ndarray] = {}
    for atomic_number, vec in atom_init.items():
        try:
            symbol = Element.from_Z(int(atomic_number)).symbol
        except Exception:
            continue
        features[symbol] = np.asarray(vec, dtype=np.float32)
    return features


def _element_signals(structure) -> Dict[str, Dict[str, np.ndarray]]:
    """Group fractional coordinates by element, in order of first appearance."""
    signals: Dict[str, Dict[str, np.ndarray]] = {}
    for site in structure:
        symbol = site.species_string
        frac = site.frac_coords
        if symbol not in signals:
            signals[symbol] = {"X": [], "Y": [], "Z": []}
        signals[symbol]["X"].append(frac[0])
        signals[symbol]["Y"].append(frac[1])
        signals[symbol]["Z"].append(frac[2])
    for symbol in signals:
        for axis in ("X", "Y", "Z"):
            signals[symbol][axis] = np.asarray(signals[symbol][axis], dtype=np.float32)
    return signals


def _bond_length_stats(signals, lattice_matrix, rng: np.random.Generator,
                       radius: float = PAIR_RADIUS,
                       max_atoms_per_pair: int = MAX_ATOMS_PER_PAIR) -> np.ndarray:
    """Mean, std, min, max and count of pair distances for distinct element pairs."""
    elements = list(signals.keys())
    out = []
    for i, elem_a in enumerate(elements):
        for j, elem_b in enumerate(elements):
            if i >= j:
                continue
            coords_a = np.column_stack(
                [signals[elem_a]["X"], signals[elem_a]["Y"], signals[elem_a]["Z"]]
            )
            coords_b = np.column_stack(
                [signals[elem_b]["X"], signals[elem_b]["Y"], signals[elem_b]["Z"]]
            )
            if len(coords_a) > max_atoms_per_pair:
                idx = rng.choice(len(coords_a), max_atoms_per_pair, replace=False)
                coords_a = coords_a[idx]
            if len(coords_b) > max_atoms_per_pair:
                idx = rng.choice(len(coords_b), max_atoms_per_pair, replace=False)
                coords_b = coords_b[idx]

            delta = coords_b[None, :, :] - coords_a[:, None, :]      # (na, nb, 3)
            real = delta @ np.asarray(lattice_matrix, dtype=np.float32).T
            dist = np.linalg.norm(real, axis=-1).ravel()
            dist = dist[(dist > 0.01) & (dist <= radius)]

            if dist.size:
                out.extend([dist.mean(), dist.std(), dist.min(), dist.max(), float(dist.size)])
            else:
                out.extend([0.0, 0.0, 0.0, 0.0, 0.0])
    return np.asarray(out, dtype=np.float32)


def _coordinate_comparison(signals) -> np.ndarray:
    """Per-axis, per-element-pair Pearson correlation and absolute differences."""
    elements = list(signals.keys())
    feats = []
    for axis in ("X", "Y", "Z"):
        for i, elem_a in enumerate(elements):
            for j, elem_b in enumerate(elements):
                if i >= j:
                    continue
                a = signals[elem_a][axis]
                b = signals[elem_b][axis]
                if a.size == 0 or b.size == 0:
                    feats.extend([0.0, 0.0, 0.0])
                    continue
                n = max(a.size, b.size)
                aa = np.pad(a, (0, n - a.size), constant_values=0)
                bb = np.pad(b, (0, n - b.size), constant_values=0)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    corr = np.corrcoef(aa, bb)[0, 1]
                corr = 0.0 if np.isnan(corr) else float(corr)
                diff = np.abs(aa - bb)
                feats.extend([corr, float(diff.mean()), float(diff.min())])
    return np.asarray(feats, dtype=np.float32)


def _element_counts(signals, max_elements: int = MAX_ELEMENTS) -> np.ndarray:
    counts = [len(signals[elem]["X"]) for elem in signals]
    counts += [0] * (max_elements - len(counts))
    return np.asarray(counts[:max_elements], dtype=np.float32)


def cif_roundtrip(structure):
    """Write a structure to CIF text and parse it back.

    The training pipeline read structures from CIF files written out of the
    matbench tables, so coordinates carry the CIF text precision.  Applying the
    same write/read step to in-memory matbench structures reproduces the cached
    input tensors exactly.
    """
    from pymatgen.core import Structure
    from pymatgen.io.cif import CifWriter

    return Structure.from_str(str(CifWriter(structure)), fmt="cif")


def structure_to_tensors(structure, element_features: Optional[Dict[str, np.ndarray]] = None,
                         rng: Optional[np.random.Generator] = None,
                         cif_roundtrip_input: bool = True
                         ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Convert one pymatgen ``Structure`` into the three model inputs.

    Parameters
    ----------
    structure : pymatgen Structure.
    element_features : mapping symbol -> 92-vector.  Loaded if omitted.
    rng : generator used only when an element occupies more than 20 sites
        (the paper's cached tensors used an unseeded draw for that step).
    cif_roundtrip_input : if True (default), pass the structure through a CIF
        write/read cycle first, matching the CIF files used for training.
        Set False when the structure was already parsed from a CIF file.

    Returns
    -------
    signals : float32 [10, 20, 3]
    atom_features : float32 [200, 92]
    global_features : float32 [256]
    n_atoms : int, number of occupied site rows in ``atom_features``
    """
    if element_features is None:
        element_features = load_element_features()
    if rng is None:
        rng = np.random.default_rng()
    if cif_roundtrip_input:
        structure = cif_roundtrip(structure)

    lattice = structure.lattice
    lattice_matrix = np.asarray(lattice.matrix, dtype=np.float32)

    signals = _element_signals(structure)

    # 1) coordinate signal tensor: 10 element rows x 20 positions x 3 axes
    signal_matrix = np.zeros((MAX_ELEMENTS, MAX_ATOMS, 3), dtype=np.float32)
    for row, elem in enumerate(list(signals.keys())[:MAX_ELEMENTS]):
        x, y, z = signals[elem]["X"], signals[elem]["Y"], signals[elem]["Z"]
        n = min(len(x), MAX_ATOMS)
        signal_matrix[row, :n, 0] = x[:n]
        signal_matrix[row, :n, 1] = y[:n]
        signal_matrix[row, :n, 2] = z[:n]

    # 2) global descriptor
    bond = _bond_length_stats(signals, lattice_matrix, rng)
    corr = _coordinate_comparison(signals)
    counts = _element_counts(signals)
    lattice_params = np.asarray(
        [lattice.a, lattice.b, lattice.c, lattice.alpha, lattice.beta, lattice.gamma, lattice.volume],
        dtype=np.float32,
    )
    raw = np.concatenate([bond, corr, counts, lattice_params]).astype(np.float32)
    global_features = np.zeros(GLOBAL_FEA_DIM, dtype=np.float32)
    n = min(raw.size, GLOBAL_FEA_DIM)
    global_features[:n] = raw[:n]

    # 3) atom feature matrix
    atom_rows = []
    for elem in signals:
        vec = element_features.get(elem)
        if vec is None:
            continue
        atom_rows.extend([vec] * len(signals[elem]["X"]))
    n_atoms = len(atom_rows)
    atom_features = np.zeros((MAX_TOTAL_ATOMS, ATOM_FEA_DIM), dtype=np.float32)
    if n_atoms:
        stack = np.asarray(atom_rows[:MAX_TOTAL_ATOMS], dtype=np.float32)
        atom_features[: stack.shape[0]] = stack

    return signal_matrix, atom_features, global_features, int(n_atoms)
