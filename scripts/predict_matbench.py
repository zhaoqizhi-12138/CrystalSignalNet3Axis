#!/usr/bin/env python
"""Predict formation energies (eV/atom) from a raw matbench task file.

Usage
-----
    python scripts/predict_matbench.py --input matbench_mp_e_form.json.gz --output preds.csv
    python scripts/predict_matbench.py --input matbench_mp_e_form.json.gz --limit 20
"""
import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from csignal import predict_matbench


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True, help="raw matbench *.json.gz task file")
    ap.add_argument("--output", default=None, help="CSV path for predictions")
    ap.add_argument("--checkpoint", default=None, help="model checkpoint (.pth)")
    ap.add_argument("--limit", type=int, default=None, help="predict only the first N structures")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    preds = predict_matbench(
        args.input, checkpoint_path=args.checkpoint, limit=args.limit,
        batch_size=args.batch_size, device=args.device,
    )
    for p in preds[:10]:
        print(f"{p.id}\t{p.prediction:.6f} eV/atom\tn_atoms={p.n_atoms}")
    if len(preds) > 10:
        print(f"... {len(preds)} structures in total")

    if args.output:
        with open(args.output, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["cif_id", "prediction_eV_per_atom", "n_atoms", "n_elements", "target"])
            for p in preds:
                w.writerow([p.id, f"{p.prediction:.6f}", p.n_atoms, p.n_elements,
                            "" if p.target is None else f"{p.target:.6f}"])
        print("saved:", args.output)


if __name__ == "__main__":
    main()
