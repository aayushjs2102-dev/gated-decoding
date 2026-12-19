"""Week-6 checkpoint analysis: does the evidence gate catch confident errors that the entropy gate misses?

Input: per-question records from an ungated greedy run with evidence logging on.
Each record needs `pred`, `label` and the first answer step's `top1_prob`,
`entropy` and `evidence` (for POPE the first generated token is the yes/no).
"""
from __future__ import annotations

import math


def first_step_stats(record: dict) -> dict:
    s = record["steps"][0]
    return {"correct": record["pred"] == record["label"], "top1_prob": s["top1_prob"],
            "entropy": s["entropy"], "evidence": s["evidence"]}


def _quantile(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    if not xs:
        return math.nan
    k = min(max(int(round(q * (len(xs) - 1))), 0), len(xs) - 1)
    return xs[k]


def gate_catch_report(records: list[dict], conf_threshold: float = 0.9,
                      fire_rates=(0.1, 0.2, 0.3, 0.5)) -> dict:
    """Compare the two gates at matched intervention budgets.

    For each target fire rate r, set each gate's threshold so it fires on a
    fraction r of all answers, then report what share of confident errors
    (wrong with p(top1) >= conf_threshold) and of all errors each gate catches.
    Matching the budget keeps the comparison fair: any gate catches more if it
    simply fires more often.
    """
    st = [first_step_stats(r) for r in records]
    errors = [s for s in st if not s["correct"]]
    conf_err = [s for s in errors if s["top1_prob"] >= conf_threshold]
    ent, ev = [s["entropy"] for s in st], [s["evidence"] for s in st]
    rows = []
    for r in fire_rates:
        tau_ent = _quantile(ent, 1 - r)   # entropy gate fires when entropy > tau
        tau_ev = _quantile(ev, r)         # evidence gate fires when evidence < tau

        def share(group, fires):
            return sum(fires(s) for s in group) / len(group) if group else math.nan

        def fires_ent(s): return s["entropy"] > tau_ent
        def fires_ev(s): return s["evidence"] < tau_ev
        rows.append({"fire_rate": r, "tau_entropy": tau_ent, "tau_evidence": tau_ev,
                     "entropy_catches_conf_err": share(conf_err, fires_ent),
                     "evidence_catches_conf_err": share(conf_err, fires_ev),
                     "entropy_catches_err": share(errors, fires_ent),
                     "evidence_catches_err": share(errors, fires_ev),
                     "entropy_fires_on_correct": share([s for s in st if s["correct"]], fires_ent),
                     "evidence_fires_on_correct": share([s for s in st if s["correct"]], fires_ev)})
    return {"n": len(st), "n_errors": len(errors), "n_confident_errors": len(conf_err),
            "conf_threshold": conf_threshold, "rows": rows}
