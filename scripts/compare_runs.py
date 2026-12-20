"""List the questions where a decoding mode changed the plain (greedy) answer.

    python scripts/compare_runs.py results/adv500_b0
Prints one line per flipped question with the first answer token's confidence,
entropy and visual evidence, then a count of helpful vs harmful flips per mode.
"""
import json
import os
import sys


def load(path):
    return {r["question_id"]: r for r in map(json.loads, open(path))}


def main(run_dir):
    base = load(os.path.join(run_dir, "greedy.jsonl"))
    for mode in ("vcd", "entropy_gate", "evidence_gate"):
        path = os.path.join(run_dir, f"{mode}.jsonl")
        if not os.path.exists(path):
            continue
        runs, fixed, broke = load(path), 0, 0
        print(f"\n== {mode}: answers that differ from greedy ==")
        print(f"{'question':45s} label greedy->{mode[:6]:6s}  p(top1)  entropy  evidence  gated")
        for qid, r in runs.items():
            b = base[qid]
            if r["pred"] == b["pred"]:
                continue
            s0, g0 = b["steps"][0], r["steps"][0]
            fixed += r["pred"] == r["label"]
            broke += b["pred"] == b["label"]
            print(f"{r['question'][:45]:45s} {r['label']:5s} {b['pred']:>6s}->{r['pred']:6s}  "
                  f"{s0['top1_prob']:7.3f}  {s0['entropy']:7.3f}  {s0['evidence']:8.3f}  {g0['gated']}")
        print(f"-- {mode}: {fixed} fixed, {broke} broken")


if __name__ == "__main__":
    main(sys.argv[1])
