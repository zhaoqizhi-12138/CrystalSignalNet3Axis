"""CrystalSignalNet3Axis: graph-free prediction of crystal formation energies
from three-axis coordinate signals.

Exports
-------
CrystalSignalNet3Axis
    The network (torch.nn.Module).
load_model
    Load a trained checkpoint and return the model in eval mode.
structure_to_tensors
    Convert one pymatgen ``Structure`` into the three input arrays
    (signal matrix, atom matrix, global vector).
predict_structures / predict_matbench
    High-level entry points: structures -> formation energies (eV/atom).
"""

from .model import CrystalSignalNet3Axis, load_model
from .features import (
    MAX_ELEMENTS,
    MAX_ATOMS,
    MAX_TOTAL_ATOMS,
    GLOBAL_FEA_DIM,
    ATOM_FEA_DIM,
    load_element_features,
    structure_to_tensors,
    cif_roundtrip,
)
from .predict import predict_structures, predict_matbench, Prediction
from .data import (
    LmdbCrystalDataset,
    build_tensor_lmdb,
    make_loaders,
    make_split,
)
from .train import train, evaluate, metrics, set_seed, save_model

__all__ = [
    "CrystalSignalNet3Axis",
    "load_model",
    "structure_to_tensors",
    "cif_roundtrip",
    "predict_structures",
    "predict_matbench",
    "Prediction",
    "load_element_features",
    "MAX_ELEMENTS",
    "MAX_ATOMS",
    "MAX_TOTAL_ATOMS",
    "GLOBAL_FEA_DIM",
    "ATOM_FEA_DIM",
    "LmdbCrystalDataset",
    "build_tensor_lmdb",
    "make_loaders",
    "make_split",
    "train",
    "evaluate",
    "metrics",
    "set_seed",
    "save_model",
]

__version__ = "1.0.0"
