"""Network definition for CrystalSignalNet3Axis (matches the trained checkpoint).

Parameter count: 477,474.  Inputs:
  signals          float [B, 10, 20, 3]  fractional coordinates per element row
  atom_features    float [B, 200, 92]    CGCNN element feature per occupied site row
  global_features  float [B, 256]        pair statistics, coordinate comparisons,
                                          element counts and lattice parameters
"""

from __future__ import annotations

import os

import torch
import torch.nn as nn


class AxisEncoder(nn.Module):
    """One 1-D convolution stack over the 20 site positions of a single axis."""

    def __init__(self, in_channels: int = 10, hidden_dim: int = 128):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(128, hidden_dim),
            nn.ReLU(),
        )

    def forward(self, x):
        return self.encoder(x)


class ThreeAxisEncoder(nn.Module):
    """Independent encoders for x, y, z followed by a 384 -> 256 -> 128 fusion MLP."""

    def __init__(self, hidden_dim: int = 128):
        super().__init__()
        self.encoder_x = AxisEncoder(in_channels=10, hidden_dim=hidden_dim)
        self.encoder_y = AxisEncoder(in_channels=10, hidden_dim=hidden_dim)
        self.encoder_z = AxisEncoder(in_channels=10, hidden_dim=hidden_dim)
        self.interact = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim * 2),
            nn.ReLU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )

    def forward(self, signals):
        x_axis = signals[:, :, :, 0]
        y_axis = signals[:, :, :, 1]
        z_axis = signals[:, :, :, 2]
        combined = torch.cat(
            [self.encoder_x(x_axis), self.encoder_y(y_axis), self.encoder_z(z_axis)], dim=1
        )
        return self.interact(combined)


class AtomEncoder(nn.Module):
    """Site-feature MLP with a softmax attention pool over the 200 site rows."""

    def __init__(self, atom_fea_dim: int = 92, hidden_dim: int = 128):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(atom_fea_dim, 64),
            nn.ReLU(),
            nn.Linear(64, hidden_dim),
            nn.ReLU(),
        )
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.Tanh(),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        atom_features = self.mlp(x)
        attn_weights = torch.softmax(self.attention(atom_features), dim=1)
        return torch.sum(atom_features * attn_weights, dim=1)


class GlobalEncoder(nn.Module):
    """Two-layer MLP over the 256-component global structural descriptor."""

    def __init__(self, global_dim: int = 256, hidden_dim: int = 128):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(global_dim, 128),
            nn.ReLU(),
            nn.Linear(128, hidden_dim),
            nn.ReLU(),
        )

    def forward(self, x):
        return self.encoder(x)


class CrystalSignalNet3Axis(nn.Module):
    """Three-branch network: coordinate signals, atomic features, global descriptors."""

    def __init__(self, atom_fea_dim: int = 92, global_dim: int = 256,
                 hidden_dim: int = 128, dropout: float = 0.2):
        super().__init__()
        self.signal_encoder = ThreeAxisEncoder(hidden_dim=hidden_dim)
        self.atom_encoder = AtomEncoder(atom_fea_dim, hidden_dim=hidden_dim)
        self.global_encoder = GlobalEncoder(global_dim, hidden_dim=hidden_dim)
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 3, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

    def forward(self, signals, atom_features, global_features):
        combined = torch.cat(
            [
                self.signal_encoder(signals),
                self.atom_encoder(atom_features),
                self.global_encoder(global_features),
            ],
            dim=1,
        )
        return self.fusion(combined)


def load_model(checkpoint_path: str | None = None, device: str | torch.device = "cpu",
               eval_mode: bool = True) -> CrystalSignalNet3Axis:
    """Load the trained weights.

    Parameters
    ----------
    checkpoint_path : path to a .pth saved by ``torch.save`` with keys
        ``model_state_dict`` and ``model_config``.  Defaults to the released
        checkpoint shipped in ``checkpoints/``.
    device : torch device.
    """
    if checkpoint_path is None:
        here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        checkpoint_path = os.path.join(
            here, "checkpoints", "CrystalSignalNet3Axis_mae0.078723.pth"
        )
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    config = payload.get("model_config", {})
    model = CrystalSignalNet3Axis(**config)
    model.load_state_dict(payload["model_state_dict"], strict=True)
    model.to(device)
    if eval_mode:
        model.eval()
    return model
