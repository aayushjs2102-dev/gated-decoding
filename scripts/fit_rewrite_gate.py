"""Fit the detectors for block-and-rewrite decoding on an evidence probe (CPU only, needs numpy).

    python scripts/fit_rewrite_gate.py results/probe200/probe.jsonl --flag-rate 0.2 --out-dir gates

Trains on the first mention of each object in a caption, because repeat mentions
are rarely invented and are never flagged. Writes two detectors with the same
flag rate on the probe:
  rewrite_basic.json     entropy, confidence and position (one forward pass per word)
  rewrite_evidence.json  the same plus visual evidence against four blanks (five passes)
"""
import argparse
import json
import math
import os

import numpy as np

BLANKS = ["text_only", "black", "gray", "vcd_noise"]


def first_mentions(record):
    seen = set()
    for m in record["mentions"]:
        if m["obj"] not in seen:
            seen.add(m["obj"])
            yield m


def fit(X, y):
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = np.c_[np.ones(len(X)), (X - mu) / sd]
    w, ridge = np.zeros(Z.shape[1]), np.diag([0.0] + [1.0] * X.shape[1])
    for _ in range(50):
        p = 1 / (1 + np.exp(-Z @ w))
        w += np.linalg.solve(Z.T @ (Z * (p * (1 - p))[:, None]) + ridge, Z.T @ (y - p) - ridge @ w)
    return mu, sd, w, 1 / (1 + np.exp(-Z @ w))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("probe")
    ap.add_argument("--flag-rate", type=float, default=0.2, help="share of first mentions to flag on the probe")
    ap.add_argument("--basic-only", action="store_true",
                    help="fit only rewrite_basic.json; enough for a plain run's greedy.jsonl, which has no multi-blank evidence")
    ap.add_argument("--out-dir", default="gates")
    args = ap.parse_args()
    with open(args.probe) as f:
        records = [json.loads(line) for line in f]
    mentions = [m for r in records for m in first_mentions(r)]
    y = np.array([m["hallucinated"] for m in mentions], dtype=float)
    os.makedirs(args.out_dir, exist_ok=True)
    for name, blanks in (("rewrite_basic", []),) if args.basic_only else (("rewrite_basic", []), ("rewrite_evidence", BLANKS)):
        X = np.array([[m["entropy"], m["top1_prob"], math.log1p(m["step"])] + [m["evidence"][b] for b in blanks] for m in mentions])
        mu, sd, w, risk = fit(X, y)
        tau = float(np.quantile(risk, 1 - args.flag_rate))
        flagged = risk > tau
        out = {"blanks": blanks, "features": ["entropy", "top1_prob", "log_position"] + [f"ev_{b}" for b in blanks],
               "mean": mu.tolist(), "std": sd.tolist(), "coef": w[1:].tolist(), "intercept": float(w[0]), "tau": tau,
               "flag_rate": args.flag_rate, "n_mentions": len(y), "n_hallucinated": int(y.sum()),
               "train_precision": float(y[flagged].mean()), "train_recall": float(flagged[y == 1].mean()),
               "train_image_ids": [r["image_id"] for r in records]}
        path = os.path.join(args.out_dir, f"{name}.json")
        with open(path, "w") as f:
            json.dump(out, f, indent=2)
        print(f"{path}: tau={tau:.3f} precision={out['train_precision']:.2f} recall={out['train_recall']:.2f} "
              f"on {len(y)} first mentions ({int(y.sum())} invented)")


if __name__ == "__main__":
    main()
