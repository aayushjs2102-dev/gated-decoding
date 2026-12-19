"""Run LLaVA-1.5 on a POPE slice with each decoding mode and write results + metrics.

Example (Kaggle T4 / any 16 GB+ GPU):
    python scripts/run_pope.py --n 100 --category adversarial \
        --modes greedy vcd entropy_gate evidence_gate --out results/pope_adv_100
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import asdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import torch  # noqa: E402

from gatedvcd import MODES, DecodeConfig, generate  # noqa: E402
from gatedvcd.analysis import gate_catch_report  # noqa: E402
from gatedvcd.blank import BLANKS  # noqa: E402
from gatedvcd.models import LLAVA_15_7B, POPE_SUFFIX, llava_two_branch, load_llava  # noqa: E402
from gatedvcd.pope import (CATEGORIES, apply_label_overrides, load_label_overrides,  # noqa: E402
                           load_pope, parse_yes_no, pope_metrics)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=LLAVA_15_7B)
    ap.add_argument("--category", default="adversarial", choices=CATEGORIES)
    ap.add_argument("--n", type=int, default=100, help="questions (balanced yes/no); 0 = all")
    ap.add_argument("--modes", nargs="+", default=list(MODES), choices=MODES)
    ap.add_argument("--blank", default="black", choices=BLANKS)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--tau-evidence", type=float, default=1.0)
    ap.add_argument("--tau-entropy", type=float, default=2.0)
    ap.add_argument("--match-fire-rate", type=float, default=None,
                    help="set both gate thresholds from the greedy run so each gate fires on this share of "
                         "answers (first token); overrides --tau-*; needs greedy listed first in --modes")
    ap.add_argument("--max-new-tokens", type=int, default=8, help="POPE answers are one word")
    ap.add_argument("--label-overrides", default=None, help="JSON/CSV of corrected labels (e.g. RePOPE)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/pope")
    args = ap.parse_args(argv)

    os.makedirs(args.out, exist_ok=True)
    samples = load_pope(args.category, n=args.n or None, seed=args.seed)
    if args.label_overrides:
        samples = apply_label_overrides(samples, load_label_overrides(args.label_overrides))
    print(f"{len(samples)} POPE/{args.category} questions")

    model, processor = load_llava(args.model)
    summary = {"args": vars(args), "torch": torch.__version__, "modes": {}}

    if args.match_fire_rate is not None and args.modes[0] != "greedy":
        ap.error("--match-fire-rate needs greedy as the first mode")
    tau_ev, tau_ent = args.tau_evidence, args.tau_entropy

    for mode in args.modes:
        cfg = DecodeConfig(mode=mode, alpha=args.alpha, beta=args.beta, tau_evidence=tau_ev,
                           tau_entropy=tau_ent, max_new_tokens=args.max_new_tokens, seed=args.seed)
        records, t0 = [], time.time()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        for i, s in enumerate(samples):
            lm = llava_two_branch(model, processor, s["image"], s["question"] + POPE_SUFFIX, blank=args.blank, seed=args.seed)
            res = generate(lm, cfg)
            rec = {"question_id": s["question_id"], "question": s["question"], "label": s["answer"],
                   "pred": parse_yes_no(res.text), **res.to_dict()}
            records.append(rec)
            if i % 20 == 0:
                print(f"[{mode}] {i}/{len(samples)}  {s['question']!r} -> {res.text!r} (label {s['answer']})")
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        secs = time.time() - t0
        with open(os.path.join(args.out, f"{mode}.jsonl"), "w") as f:
            for r in records:
                f.write(json.dumps(r) + "\n")
        m = pope_metrics([r["pred"] for r in records], [r["label"] for r in records])
        m["gate_rate"] = sum(r["gate_rate"] for r in records) / len(records)
        m["sec_per_question"] = secs / len(records)
        summary["modes"][mode] = {"config": asdict(cfg), "metrics": m}
        if mode == "greedy":
            rates = (0.1, 0.2, 0.3, 0.5) if args.match_fire_rate is None else (args.match_fire_rate,)
            summary["gate_catch_report"] = gate_catch_report(records, fire_rates=rates)
            if args.match_fire_rate is not None:
                row = summary["gate_catch_report"]["rows"][0]
                tau_ev, tau_ent = row["tau_evidence"], row["tau_entropy"]
                summary["matched_thresholds"] = {"fire_rate": args.match_fire_rate,
                                                 "tau_evidence": tau_ev, "tau_entropy": tau_ent}
                print(f"matched fire rate {args.match_fire_rate}: tau_evidence={tau_ev:.3f} tau_entropy={tau_ent:.3f}")
        print(f"[{mode}] " + "  ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in m.items()))

    if torch.cuda.is_available():
        summary["peak_gpu_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"wrote {args.out}/summary.json")


if __name__ == "__main__":
    main()
