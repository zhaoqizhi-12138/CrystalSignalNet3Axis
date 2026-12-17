"""Data pipeline: raw matbench task file -> cached input tensors -> splits.

The tensor cache is an LMDB store with one pickled record per structure:

    {
        "signals":         float32 [10, 20, 3],
        "atom_features":   float32 [200, 92],
        "global_features": float32 [256],
        "target":          float,
        "n_atoms":         int,
        "n_elements":      int,
        "cif_id":          str,   e.g. "mat_12345"
    }

This is exactly the layout used for training the released checkpoint.
"""

from __future__ import annotations

import gzip
import json
import os
import pickle
import shutil
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset

from .features import (
    ATOM_FEA_DIM,
    GLOBAL_FEA_DIM,
    MAX_ATOMS,
    MAX_ELEMENTS,
    MAX_TOTAL_ATOMS,
    load_element_features,
    structure_to_tensors,
)

SEED = 922
LMDB_MAP_SIZE = 16 * 1024 ** 3


class LmdbCrystalDataset(Dataset):
    """Read-only dataset over the LMDB tensor cache."""

    def __init__(self, lmdb_path: str):
        import lmdb

        self.env = lmdb.open(lmdb_path, readonly=True, lock=False)
        self.txn = self.env.begin()
        self.n = self.txn.stat()["entries"]

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int):
        data = pickle.loads(self.txn.get(f"{idx:08d}".encode()))
        return {
            "signal_matrix": torch.from_numpy(np.asarray(data["signals"], dtype=np.float32)),
            "atom_features": torch.from_numpy(np.asarray(data["atom_features"], dtype=np.float32)),
            "global_features": torch.from_numpy(np.asarray(data["global_features"], dtype=np.float32)),
            "target": torch.tensor([float(data["target"])], dtype=torch.float32),
            "n_atoms": int(data["n_atoms"]),
            "n_elements": int(data["n_elements"]),
            "cif_id": data["cif_id"],
        }

    def close(self):
        if getattr(self, "txn", None) is not None:
            self.txn = None
        if getattr(self, "env", None) is not None:
            self.env.close()
            self.env = None


def collate_fn(batch):
    return {
        "signal_matrix": torch.stack([item["signal_matrix"] for item in batch]),
        "atom_features": torch.stack([item["atom_features"] for item in batch]),
        "global_features": torch.stack([item["global_features"] for item in batch]),
        "target": torch.stack([item["target"] for item in batch]),
        "n_atoms": torch.tensor([item["n_atoms"] for item in batch], dtype=torch.long),
        "n_elements": torch.tensor([item["n_elements"] for item in batch], dtype=torch.long),
        "cif_ids": [item["cif_id"] for item in batch],
    }


def make_split(n: int, seed: int = SEED, ratios: Tuple[float, float, float] = (0.6, 0.2, 0.2)):
    """60/20/20 split of a shuffled index range (paper protocol, seed 922).

    Returns ``(train_idx, val_idx, test_idx)`` as integer arrays.
    """
    indices = np.arange(n)
    rng = np.random.RandomState(seed)
    perm = rng.permutation(n)
    train_end = int(n * ratios[0])
    val_end = train_end + int(n * ratios[1])
    return perm[:train_end], perm[train_end:val_end], perm[val_end:]


def _read_matbench(path: str, limit: Optional[int] = None):
    """Yield ``(index, structure_dict, target)`` from a raw matbench json.gz."""
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        payload = json.load(fh)
    columns = payload["columns"]
    data = payload["data"]
    label_idx = None
    for name in ("e_form", "target"):
        if name in columns:
            label_idx = columns.index(name)
            break
    for i, row in enumerate(data[: limit if limit is not None else len(data)]):
        raw = row[0]
        st = raw if isinstance(raw, dict) else json.loads(raw)
        target = float(row[label_idx]) if label_idx is not None else 0.0
        yield i, st, target


def build_tensor_lmdb(matbench_path: str, out_dir: str, limit: Optional[int] = None,
                      cif_roundtrip: bool = True, seed: Optional[int] = None,
                      verbose: bool = True) -> str:
    """Convert a raw matbench task file into the LMDB tensor cache.

    Parameters
    ----------
    matbench_path : path to ``matbench_*.json.gz`` as published by matbench
        (e.g. ``matbench_mp_e_form.json.gz``).
    out_dir : output directory; the cache is written to ``<out_dir>/data.lmdb``.
    limit : optional cap on the number of structures (useful for a smoke test).
    cif_roundtrip : pass each structure through a CIF write/read cycle before
        feature computation.  The published cache was built from CIF files and
        this flag reproduces its coordinate precision; leave True to match it.
    seed : fixes the random subsample drawn when an element occupies more than
        20 sites.  ``None`` keeps the paper's unseeded behaviour.
    """
    import lmdb
    from pymatgen.core import Structure

    os.makedirs(out_dir, exist_ok=True)
    lmdb_path = os.path.join(out_dir, "data.lmdb")
    if os.path.exists(lmdb_path):
        shutil.rmtree(lmdb_path)

    element_features = load_element_features()
    rng = np.random.default_rng(seed)
    env = lmdb.open(lmdb_path, map_size=LMDB_MAP_SIZE, writemap=False)
    txn = env.begin(write=True)

    n = 0
    for i, st_dict, target in _read_matbench(matbench_path, limit=limit):
        structure = Structure.from_dict(st_dict)
        if cif_roundtrip:
            from .features import cif_roundtrip as _rt
            structure = _rt(structure)
        sig, atom, glob, na = structure_to_tensors(
            structure, element_features, rng=rng, cif_roundtrip_input=False
        )
        n_elements = len({site.species_string for site in structure})
        record = {
            "signals": sig,
            "atom_features": atom,
            "global_features": glob,
            "target": float(target),
            "n_atoms": na,
            "n_elements": n_elements,
            "cif_id": f"mat_{i}",
        }
        txn.put(f"{n:08d}".encode(), pickle.dumps(record, protocol=pickle.HIGHEST_PROTOCOL))
        n += 1
        if n % 2000 == 0:
            txn.commit()
            txn = env.begin(write=True)
            if verbose:
                print(f"  {n} structures written", flush=True)
    txn.commit()
    env.close()
    if verbose:
        print(f"wrote {n} records to {lmdb_path}")
    return lmdb_path


def make_loaders(lmdb_path: str, batch_size: int = 256, seed: int = SEED,
                 shuffle_train: bool = True):
    """Build the paper's 60/20/20 train/val/test loaders."""
    dataset = LmdbCrystalDataset(lmdb_path)
    tr, va, te = make_split(len(dataset), seed=seed)
    train_loader = DataLoader(Subset(dataset, tr), batch_size=batch_size,
                              shuffle=shuffle_train, collate_fn=collate_fn)
    val_loader = DataLoader(Subset(dataset, va), batch_size=batch_size,
                            shuffle=False, collate_fn=collate_fn)
    test_loader = DataLoader(Subset(dataset, te), batch_size=batch_size,
                             shuffle=False, collate_fn=collate_fn)
    return dataset, train_loader, val_loader, test_loader
