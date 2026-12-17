#!/usr/bin/env python
"""Train CrystalSignalNet3Axis from a raw matbench task file (paper protocol).

Usage
-----
    python scripts/train.py --matbench matbench_mp_e_form.json.gz --out checkpoints
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from csignal import (
    CrystalSignalNet3Axis,
    build_tensor_lmdb,
    evaluate,
    make_loaders,
    save_model,
    train,
)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--matbench", required=True, help="raw matbench *.json.gz task file")
    ap.add_argument("--out", default="checkpoints", help="output directory for the checkpoint")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=922)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--cache-dir", default="cache", help="directory for the LMDB tensor cache")
    args = ap.parse_args()

    lmdb_path = os.path.join(args.cache_dir, "data.lmdb")
    if not os.path.exists(lmdb_path):
        build_tensor_lmdb(args.matbench, args.cache_dir)

    dataset, train_loader, val_loader, test_loader = make_loaders(
        lmdb_path, batch_size=args.batch_size, seed=args.seed
    )
    print(f"split sizes: train {len(train_loader.dataset)}, "
          f"val {len(val_loader.dataset)}, test {len(test_loader.dataset)}")

    model = CrystalSignalNet3Axis()
    print("parameters:", sum(p.numel() for p in model.parameters()))
    model, history = train(
        model, train_loader, val_loader, epochs=args.epochs, lr=args.lr,
        device=args.device, seed=args.seed,
    )
    test = evaluate(model, test_loader, device=args.device)
    print("test:", {k: round(v, 6) for k, v in test.items()})

    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, f"CrystalSignalNet3Axis_mae{test['MAE']:.6f}.pth")
    save_model(model, path, test_mae=test["MAE"])
    print("saved:", path)
    dataset.close()


if __name__ == "__main__":
    main()
