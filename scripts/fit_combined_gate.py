"""Fit the combined gate on an evidence probe and save it as JSON (CPU only).

    pip install scikit-learn
    python scripts/fit_combined_gate.py results/probe200/probe.jsonl --fire-rate 0.2 --out gates/combined_gate.json

Fits a logistic regression on object words (label: hallucinated or not), then
sets the threshold so the gate fires on `fire-rate` of *all* decoding steps in the
probe captions. Also stores the matched thresholds for the entropy gate and the
single-blank evidence gate, and the probe's image ids so evaluation can exclude them.
"""
import argparse
import json
import math
import os

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("probe")
    ap.add_argument("--fire-rate", type=float, default=0.2)
    ap.add_argument("--blanks", nargs="+", default=["text_only", "black", "gray", "vcd_noise"])
    ap.add_argument("--contrast-blank", default="vcd_noise", help="blank used by the single-blank evidence gate threshold")
    ap.add_argument("--out", default="gates/combined_gate.json")
    args = ap.parse_args()
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score

    feats = ["entropy", "top1_prob", "log_position"] + [f"ev_{b}" for b in args.blanks]
    R = [json.loads(line) for line in open(args.probe)]

    def row(s, pos):
        d = {"entropy": s["entropy"], "top1_prob": s["top1_prob"], "log_position": math.log1p(pos)}
        d.update({f"ev_{b}": s["evidence"][b] for b in args.blanks})
        return [d[f] for f in feats]

    X = np.array([row(r["steps"][m["step"]], m["step"]) for r in R for m in r["mentions"]])
    y = np.array([m["hallucinated"] for r in R for m in r["mentions"]], dtype=int)
    mu, sd = X.mean(0), X.std(0) + 1e-9
    clf = LogisticRegression(max_iter=2000).fit((X - mu) / sd, y)

    S = np.array([row(s, i) for r in R for i, s in enumerate(r["steps"])])
    score = clf.predict_proba((S - mu) / sd)[:, 1]
    tau = float(np.quantile(score, 1 - args.fire_rate))
    out = {"blanks": args.blanks, "features": feats, "mean": mu.tolist(), "std": sd.tolist(),
           "coef": clf.coef_[0].tolist(), "intercept": float(clf.intercept_[0]), "tau": tau,
           "fire_rate": args.fire_rate,
           "tau_entropy": float(np.quantile(S[:, 0], 1 - args.fire_rate)),
           "tau_evidence": float(np.quantile(S[:, feats.index(f"ev_{args.contrast_blank}")], args.fire_rate)),
           "contrast_blank_for_tau_evidence": args.contrast_blank,
           "train_auroc_mentions": float(roc_auc_score(y, clf.predict_proba((X - mu) / sd)[:, 1])),
           "n_mentions": int(len(y)), "n_hallucinated": int(y.sum()),
           "train_image_ids": [r["image_id"] for r in R]}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print("weights (standardised):")
    for f_, c in zip(feats, out["coef"]):
        print(f"  {f_:14s} {c:+.3f}")
    print({k: out[k] for k in ("tau", "tau_entropy", "tau_evidence", "train_auroc_mentions", "n_mentions", "n_hallucinated")})


if __name__ == "__main__":
    main()
