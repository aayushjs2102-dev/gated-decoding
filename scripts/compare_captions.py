"""Paired comparison of caption runs on the same images (CPU only, needs numpy).

    python scripts/compare_captions.py --coco-dir coco --plain results/combined200/greedy.jsonl \
        --runs noimage_vcd=results/noimage200/vcd.jsonl noimage_combined=results/noimage200/combined_gate.jsonl \
        --probe results/probe200/probe.jsonl

For each run it prints CHAIR, recall and length, the difference from plain decoding
with image-level bootstrap 95% CIs, and a length control: the plain captions cut to
at most the run's word count, image by image. It also reports the run's recall minus
that of plain captions cut at whatever fixed length gives the same CHAIR score, which
shows whether the method beats simply writing less.

With --probe it also tests dropping flagged sentences instead of rewriting words.
A logistic detector is fitted on the probe's object words, and its threshold is the
lowest one that keeps --keep-recall of plain recall on the probe images. The first
sentence is always kept. The plain run and the probe must use the same noise evidence.
"""
import argparse
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src", "gatedvcd"))
from chair import Chair, load_coco_ground_truth, load_synonyms  # noqa: E402  (imported directly to avoid needing torch)

NAMES = ("chair_s", "chair_i", "recall", "words")
FEATURE_SETS = {"entropy": ("entropy",), "position": ("position",),
                "no evidence": ("entropy", "top1_prob", "position"),
                "all signals": ("entropy", "top1_prob", "position", "evidence")}


def load(path):
    with open(path) as f:
        return {r["image_id"]: r for r in map(json.loads, f)}


def counts(caption, gt, chair):
    ms = chair.mentions(caption)
    hal = sum(m.obj not in gt for m in ms)
    return hal > 0, hal, len(ms), len({m.obj for m in ms} & gt), len(gt), len(caption.split())


def metrics(c):
    t = c.sum(-2)
    return np.stack([t[..., 0] / c.shape[-2], t[..., 1] / t[..., 2], t[..., 3] / t[..., 4], t[..., 5] / c.shape[-2]], -1)


def feature(m, name):
    if name == "position":
        return np.log1p(m["step"])
    if name == "evidence":
        return m["evidence"]["vcd_noise"] if isinstance(m["evidence"], dict) else m["evidence"]
    return m[name]


def fit_detector(mentions, names):
    X = np.array([[feature(m, n) for n in names] for m in mentions])
    y = np.array([m["hallucinated"] for m in mentions], dtype=float)
    mu, sd = X.mean(0), X.std(0)
    Z = np.c_[np.ones(len(X)), (X - mu) / sd]
    w, ridge = np.zeros(Z.shape[1]), np.diag([0.0] + [1.0] * len(names))
    for _ in range(50):
        p = 1 / (1 + np.exp(-Z @ w))
        w += np.linalg.solve(Z.T @ (Z * (p * (1 - p))[:, None]) + ridge, Z.T @ (y - p) - ridge @ w)
    return lambda m: 1 / (1 + np.exp(-(w[0] + w[1:] @ ((np.array([feature(m, n) for n in names]) - mu) / sd))))


def drop_sentences(record, detector, tau, chair):
    text = record["caption"]
    cuts = [0] + [m.end() for m in re.finditer(r"[.!?]\s+", text)] + [len(text)]
    risks = [(m.char, detector(r)) for m, r in zip(chair.mentions(text), record["mentions"], strict=True)]
    keep = [text[a:b] for i, (a, b) in enumerate(zip(cuts, cuts[1:]))
            if i == 0 or all(r <= tau for c, r in risks if a <= c < b)]
    return "".join(keep).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coco-dir", required=True)
    ap.add_argument("--plain", required=True)
    ap.add_argument("--runs", nargs="*", default=[], metavar="NAME=PATH")
    ap.add_argument("--probe")
    ap.add_argument("--keep-recall", type=float, default=0.95)
    ap.add_argument("--synonyms")
    ap.add_argument("--word-sense", action="store_true",
                    help="skip caption words used in another sense, e.g. the colour orange (ground truth is unchanged)")
    ap.add_argument("--bootstrap", type=int, default=3000)
    args = ap.parse_args()
    if args.probe and args.word_sense:
        ap.error("--probe uses the mentions stored in the files, which follow standard CHAIR")

    chair = Chair(load_synonyms(args.synonyms))
    ann = os.path.join(args.coco_dir, "annotations")
    gt = load_coco_ground_truth(os.path.join(ann, "instances_val2017.json"), os.path.join(ann, "captions_val2017.json"), chair)
    chair.word_sense = args.word_sense
    plain = load(args.plain)
    ids = sorted(plain)
    draws = np.random.default_rng(0).integers(0, len(ids), (args.bootstrap, len(ids)))

    def score(captions, image_ids=ids):
        return np.array([counts(c, gt[i], chair) for c, i in zip(captions, image_ids)], dtype=float)

    def show(name, c, ref=None):
        print(f"{name:32s} " + "  ".join(f"{n}={v:.3f}" for n, v in zip(NAMES, metrics(c))))
        if ref is not None:
            d = metrics(c) - metrics(ref)
            lo, hi = np.percentile(metrics(c[draws]) - metrics(ref[draws]), [2.5, 97.5], axis=0)
            print(" " * 6 + "vs plain: " + "  ".join(f"{n} {a:+.3f} [{b:+.3f}, {e:+.3f}]" for n, a, b, e in zip(NAMES, d, lo, hi)))

    base = score([plain[i]["caption"] for i in ids])
    show("plain", base)
    lengths = range(20, 161)
    cuts = [score([" ".join(plain[i]["caption"].split()[:n]) for i in ids]) for n in lengths] if args.runs else []
    cut_all = [metrics(c) for c in cuts]
    cut_boot = [metrics(c[draws]) for c in cuts]

    def cut_recall(table, value, col):
        """Recall of cut plain captions at a CHAIR value (monotone curve, linear interpolation)."""
        return np.interp(value, np.maximum.accumulate(table[:, col]), np.maximum.accumulate(table[:, 2]))

    for spec in args.runs:
        name, path = spec.split("=", 1)
        run = load(path)
        if sorted(run) != ids:
            ap.error(f"{name} covers different images from the plain run")
        show(name, score([run[i]["caption"] for i in ids]), base)
        c = score([run[i]["caption"] for i in ids])
        m, boot = metrics(c), metrics(c[draws])
        for col in (0, 1):
            gain = m[2] - cut_recall(np.array(cut_all), m[col], col)
            table = np.stack(cut_boot)
            g = [boot[q, 2] - cut_recall(table[:, q], boot[q, col], col) for q in range(len(draws))]
            lo, hi = np.percentile(g, [2.5, 97.5])
            print(f"      recall vs plain cut to the same {NAMES[col]}: {gain:+.3f} [{lo:+.3f}, {hi:+.3f}]")
        show(f"  plain cut to {name}", score([" ".join(plain[i]["caption"].split()[:len(run[i]["caption"].split())]) for i in ids]))

    if args.probe:
        probe = load(args.probe)
        pids = sorted(probe)
        if set(pids) & set(ids):
            ap.error("probe and evaluation images overlap")
        target = args.keep_recall * metrics(score([probe[i]["caption"] for i in pids], pids))[2]
        for name, feats in FEATURE_SETS.items():
            det = fit_detector([m for i in pids for m in probe[i]["mentions"]], feats)
            tau = next(t for t in np.linspace(0.02, 1, 99)
                       if metrics(score([drop_sentences(probe[i], det, t, chair) for i in pids], pids))[2] >= target)
            show(f"drop flagged ({name})", score([drop_sentences(plain[i], det, tau, chair) for i in ids]), base)


if __name__ == "__main__":
    main()
