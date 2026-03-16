from __future__ import annotations

import argparse
import csv
import json

from .pipeline import build_augmented_features, build_base_features
from .postprocess import adjust_probabilities
from .preprocessing import parse_can_csv


def _read_labels(path: str, label_col: str) -> list[int]:
    labels = []
    with open(path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            labels.append(int(row.get(label_col, "0") or 0))
    return labels


def _write_json(path: str, obj: object) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f)


def main() -> None:
    ap = argparse.ArgumentParser(description="CAN-LSS-Mamba feature pipeline")
    ap.add_argument("--input", required=True, help="Path to CAN CSV with Timestamp,ID,DLC,DATA")
    ap.add_argument("--output-prefix", default="out", help="Output file prefix")
    ap.add_argument("--label-col", default=None, help="Optional label column for behaviour feature generation")
    ap.add_argument("--k-attack", type=int, default=4, help="Number of attack classes (excluding normal=0)")
    ap.add_argument("--per-id-dt", action="store_true", help="Use per-ID inter-arrival deltas")
    ap.add_argument("--apply-adjust", action="store_true", help="Apply probability adjuster on uniform mock probabilities")
    args = ap.parse_args()

    records = parse_can_csv(args.input)
    base = build_base_features(records, per_id_dt=args.per_id_dt)
    _write_json(f"{args.output_prefix}_x_base.json", base["x_base"])
    _write_json(f"{args.output_prefix}_time_features.json", base["time_features"])

    if args.label_col is not None:
        y_hat = _read_labels(args.input, args.label_col)
        aug = build_augmented_features(base["x_base"], y_hat_temp=y_hat, k_attack=args.k_attack)
        _write_json(f"{args.output_prefix}_x_full.json", aug["x_full"])
        _write_json(f"{args.output_prefix}_phi_std.json", aug["phi_std"])

        if args.apply_adjust:
            c = int(args.k_attack + 1)
            probs = [[1.0 / c for _ in range(c)] for _ in range(len(y_hat))]
            probs_adj = adjust_probabilities(probs=probs, y_hat=y_hat)
            _write_json(f"{args.output_prefix}_probs_adjusted.json", probs_adj)


if __name__ == "__main__":
    main()
