"""Inference entry points: matbench data -> predicted formation energies."""

from __future__ import annotations

import gzip
import json
from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np
import torch

from .features import (
    ATOM_FEA_DIM,
    GLOBAL_FEA_DIM,
    MAX_ATOMS,
    MAX_ELEMENTS,
    MAX_TOTAL_ATOMS,
    load_element_features,
    structure_to_tensors,
)
from .model import CrystalSignalNet3Axis, load_model


@dataclass
class Prediction:
    """One structure's prediction (formation energy in eV/atom)."""

    id: str
    prediction: float
    n_atoms: int
    n_elements: int
    target: Optional[float] = None   # reference label when present in the input


def load_matbench_json(path: str, limit: Optional[int] = None):
    """Load a raw matbench task file (``*.json.gz``).

    Returns a list of ``(index, pymatgen Structure, target)``.  ``target`` is
    read from the task label column (``e_form`` for both tasks in the paper)
    and is ``None`` when that column is absent.
    """
    from pymatgen.core import Structure

    with gzip.open(path, "rt", encoding="utf-8") as fh:
        payload = json.load(fh)

    columns = payload["columns"]
    data = payload["data"]
    label_idx = None
    for name in ("e_form", "target"):
        if name in columns:
            label_idx = columns.index(name)
            break

    rows = []
    for i, row in enumerate(data[: limit if limit is not None else len(data)]):
        raw = row[0]
        structure = Structure.from_dict(raw if isinstance(raw, dict) else json.loads(raw))
        target = None
        if label_idx is not None:
            try:
                target = float(row[label_idx])
            except (TypeError, ValueError):
                target = None
        rows.append((i, structure, target))
    return rows


def _prepare_batch(structures: Sequence, element_features):
    batch = len(structures)
    signals = np.zeros((batch, MAX_ELEMENTS, MAX_ATOMS, 3), dtype=np.float32)
    atoms = np.zeros((batch, MAX_TOTAL_ATOMS, ATOM_FEA_DIM), dtype=np.float32)
    globals_ = np.zeros((batch, GLOBAL_FEA_DIM), dtype=np.float32)
    n_atoms = np.zeros(batch, dtype=np.int64)
    n_elements = np.zeros(batch, dtype=np.int64)
    for i, st in enumerate(structures):
        sig, atom, glob, na = structure_to_tensors(st, element_features)
        signals[i] = sig
        atoms[i] = atom
        globals_[i] = glob
        n_atoms[i] = na
        n_elements[i] = len({site.species_string for site in st})
    return signals, atoms, globals_, n_atoms, n_elements


@torch.no_grad()
def _forward(model, signals, atoms, globals_, batch_size: int, device):
    outs: List[np.ndarray] = []
    for start in range(0, len(signals), batch_size):
        sl = slice(start, start + batch_size)
        out = model(
            torch.from_numpy(signals[sl]).to(device),
            torch.from_numpy(atoms[sl]).to(device),
            torch.from_numpy(globals_[sl]).to(device),
        )
        outs.append(out.detach().cpu().numpy().reshape(-1))
    return np.concatenate(outs) if outs else np.empty(0, dtype=np.float32)


def predict_structures(structures: Sequence, model: Optional[CrystalSignalNet3Axis] = None,
                       checkpoint_path: Optional[str] = None, batch_size: int = 256,
                       device: str = "cpu", ids: Optional[Sequence[str]] = None
                       ) -> List[Prediction]:
    """Predict formation energy (eV/atom) for a sequence of pymatgen structures."""
    if model is None:
        model = load_model(checkpoint_path, device=device)
    model.eval()
    structures = list(structures)
    ids = list(ids) if ids is not None else [str(i) for i in range(len(structures))]
    element_features = load_element_features()
    signals, atoms, globals_, n_atoms, n_elements = _prepare_batch(structures, element_features)
    preds = _forward(model, signals, atoms, globals_, batch_size, device)
    return [
        Prediction(id=ids[i], prediction=float(preds[i]), n_atoms=int(n_atoms[i]),
                   n_elements=int(n_elements[i]))
        for i in range(len(structures))
    ]


def predict_matbench(path: str, model: Optional[CrystalSignalNet3Axis] = None,
                     checkpoint_path: Optional[str] = None, limit: Optional[int] = None,
                     batch_size: int = 256, device: str = "cpu") -> List[Prediction]:
    """Predict formation energies (eV/atom) for a raw matbench task file.

    Example
    -------
    >>> from csignal import predict_matbench
    >>> preds = predict_matbench("matbench_mp_e_form.json.gz", limit=5)
    >>> [round(p.prediction, 4) for p in preds]
    """
    rows = load_matbench_json(path, limit=limit)
    structures = [st for _, st, _ in rows]
    ids = ["mat_%d" % i for i, _, _ in rows]
    results = predict_structures(structures, model=model, checkpoint_path=checkpoint_path,
                                 batch_size=batch_size, device=device, ids=ids)
    for res, (_, _, target) in zip(results, rows):
        res.target = target
    return results
