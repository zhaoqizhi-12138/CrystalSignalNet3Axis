#!/usr/bin/env python
"""Evaluate a checkpoint on the paper's 60/20/20 test partition.

Usage
-----
    python scripts/evaluate.py --matbench matbench_mp_e_form.json.gz \
        --checkpoint checkpoints/CrystalSignalNet3Axis_mae0.078723.pth
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from csignal import build_tensor_lmdb, evaluate, make_loaders, load_model


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--matbench", required=True, help="raw matbench *.json.gz task file")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--cache-dir", default="cache")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch-size", type=int, default=256)
    args = ap.parse_args()

    lmdb_path = os.path.join(args.cache_dir, "data.lmdb")
    if not os.path.exists(lmdb_path):
        build_tensor_lmdb(args.matbench, args.cache_dir)
    dataset, _, _, test_loader = make_loaders(lmdb_path, batch_size=args.batch_size)
    model = load_model(args.checkpoint, device=args.device)
    res = evaluate(model, test_loader, device=args.device)
    print({k: round(v, 6) if isinstance(v, float) else v for k, v in res.items()})
    dataset.close()


if __name__ == "__main__":
    main()
