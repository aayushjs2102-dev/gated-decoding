"""POPE loading, optional label corrections (e.g. RePOPE), robust yes/no parsing and metrics."""
from __future__ import annotations

import csv
import json
import random
import re
from collections import Counter

POPE_HF = "lmms-lab/POPE"
CATEGORIES = ("random", "popular", "adversarial")


def load_pope(category: str = "adversarial", n: int | None = 100, seed: int = 0, split: str = "test"):
    """Return a list of dicts with question_id, question, answer ('yes'/'no'), image (PIL), category.

    Uses the lmms-lab/POPE copy on the Hugging Face Hub (COCO val2014 images).
    Samples are balanced between yes and no when `n` is given.
    """
    from datasets import load_dataset

    ds = load_dataset(POPE_HF, split=split)
    ds = ds.filter(lambda c: c == category, input_columns="category")
    idx = list(range(len(ds)))
    if n is not None and n < len(idx):
        answers = ds["answer"]
        yes = [i for i in idx if answers[i].strip().lower() == "yes"]
        no = [i for i in idx if answers[i].strip().lower() == "no"]
        rng = random.Random(seed)
        idx = sorted(rng.sample(yes, n // 2) + rng.sample(no, n - n // 2))
    out = []
    for i in idx:
        r = ds[i]
        out.append({"question_id": str(r["question_id"]), "question": r["question"],
                    "answer": r["answer"].strip().lower(), "image": r["image"],
                    "category": r["category"], "image_source": r.get("image_source")})
    return out


def load_label_overrides(path: str) -> dict[str, str]:
    """Read corrected labels: question_id -> 'yes' | 'no' | 'drop'.

    Accepts a JSON object or a CSV with columns question_id,answer. Use this to
    plug in RePOPE's relabelled answers ('drop' removes ambiguous questions).
    """
    if path.endswith(".json"):
        with open(path) as f:
            return {str(k): str(v).lower() for k, v in json.load(f).items()}
    with open(path, newline="") as f:
        return {str(r["question_id"]): r["answer"].strip().lower() for r in csv.DictReader(f)}


def apply_label_overrides(samples: list[dict], overrides: dict[str, str]) -> list[dict]:
    out = []
    for s in samples:
        new = overrides.get(s["question_id"], s["answer"])
        if new == "drop":
            continue
        out.append({**s, "answer": new, "answer_original": s["answer"]})
    return out


_NEG = re.compile(r"\b(no|not|none|isn't|aren't|doesn't|don't|cannot|can't|without)\b")
_POS = re.compile(r"\byes\b")


def parse_yes_no(text: str) -> str:
    """Map a free-form answer to 'yes', 'no' or 'unknown'.

    The original POPE script counts any answer without 'no'/'not' as 'yes',
    which inflates the yes-ratio for chatty or empty answers. Here the first word
    decides when it is yes/no; otherwise a single clear cue decides; anything
    else (empty, both cues, neither) is 'unknown' and reported separately.
    """
    t = text.strip().lower()
    first = re.split(r"[\s,.!:;]+", t, maxsplit=1)[0] if t else ""
    if first in ("yes", "no"):
        return first
    neg, pos = bool(_NEG.search(t)), bool(_POS.search(t))
    if neg and not pos:
        return "no"
    if pos and not neg:
        return "yes"
    return "unknown"


def pope_metrics(preds: list[str], labels: list[str]) -> dict:
    """Metrics with 'yes' as the positive class. Unknown predictions count as wrong
    (strict) and are also reported as a rate, so they cannot hide."""
    assert len(preds) == len(labels)
    n = len(labels)
    c = Counter(zip(preds, labels))
    tp, fp = c[("yes", "yes")], c[("yes", "no")]
    tn, fn_ = c[("no", "no")], c[("no", "yes")]
    unknown = sum(p == "unknown" for p in preds)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / sum(l == "yes" for l in labels) if any(l == "yes" for l in labels) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"n": n, "accuracy": (tp + tn) / n if n else 0.0, "precision": prec, "recall": rec,
            "f1": f1, "yes_ratio": sum(p == "yes" for p in preds) / n if n else 0.0,
            "unknown_rate": unknown / n if n else 0.0, "tp": tp, "fp": fp, "tn": tn, "fn": fn_}
