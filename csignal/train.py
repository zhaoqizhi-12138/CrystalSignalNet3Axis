"""Training loop and evaluation helpers (paper protocol).

Training protocol reproduced from Section 2.4 of the manuscript:
  Adam, MSE loss, batch size 256, 200 epochs, initial learning rate 1e-3,
  ReduceLROnPlateau on validation MSE (factor 0.5, patience 20, min_lr 1e-6),
  checkpoint selected by the lowest validation MAE.
"""

from __future__ import annotations

import random
import time

import numpy as np
import torch
import torch.nn as nn

from .model import CrystalSignalNet3Axis


def set_seed(seed: int = 922):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def metrics(target, pred):
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    target = np.asarray(target, dtype=np.float64).ravel()
    pred = np.asarray(pred, dtype=np.float64).ravel()
    mse = mean_squared_error(target, pred)
    return {
        "MAE": float(mean_absolute_error(target, pred)),
        "RMSE": float(np.sqrt(mse)),
        "MSE": float(mse),
        "R2": float(r2_score(target, pred)),
        "MaxError": float(np.max(np.abs(target - pred))),
        "n": int(target.size),
    }


@torch.no_grad()
def evaluate(model, loader, device="cpu"):
    model.eval()
    targets, preds = [], []
    for batch in loader:
        out = model(
            batch["signal_matrix"].to(device),
            batch["atom_features"].to(device),
            batch["global_features"].to(device),
        )
        targets.append(batch["target"].cpu().numpy().flatten())
        preds.append(out.cpu().numpy().flatten())
    return metrics(np.concatenate(targets), np.concatenate(preds))


def train(model, train_loader, val_loader, epochs: int = 200, lr: float = 1e-3,
          device: str = "cpu", verbose: bool = True, seed: int = 922):
    """Train with the paper protocol and return ``(model, history)``.

    The returned model holds the weights with the lowest validation MAE.
    """
    set_seed(seed)
    model.to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=20, min_lr=1e-6
    )

    best_mae = float("inf")
    best_state = None
    history = []
    t0 = time.time()
    for epoch in range(epochs):
        model.train()
        running = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            out = model(
                batch["signal_matrix"].to(device),
                batch["atom_features"].to(device),
                batch["global_features"].to(device),
            )
            loss = criterion(out, batch["target"].to(device))
            loss.backward()
            optimizer.step()
            running += loss.item()
        train_mse = running / max(1, len(train_loader))
        val = evaluate(model, val_loader, device)
        scheduler.step(val["MSE"])
        is_best = val["MAE"] < best_mae
        if is_best:
            best_mae = val["MAE"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        history.append({"epoch": epoch + 1, "train_mse": train_mse, **val})
        if verbose and ((epoch + 1) % 10 == 0 or epoch == 0):
            print(f"epoch {epoch+1:3d} | train MSE {train_mse:.6f} | "
                  f"val MAE {val['MAE']:.6f} | val R2 {val['R2']:.6f} | "
                  f"{time.time()-t0:.0f}s", flush=True)

    if best_state is not None:
        model.load_state_dict(best_state)
    if verbose:
        print(f"best validation MAE: {best_mae:.6f}")
    return model, history


def save_model(model: CrystalSignalNet3Axis, path: str, test_mae: float | None = None,
               timestamp: str | None = None):
    payload = {
        "model_class": type(model).__name__,
        "model_config": {
            "atom_fea_dim": 92,
            "global_dim": 256,
            "hidden_dim": 128,
            "dropout": 0.2,
        },
        "model_state_dict": model.state_dict(),
    }
    if test_mae is not None:
        payload["test_mae"] = float(test_mae)
    if timestamp is not None:
        payload["timestamp"] = timestamp
    torch.save(payload, path)
