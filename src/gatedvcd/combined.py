"""Combined gate: a small logistic model over per-token signals decides when to apply VCD.

Features at each decoding step (for the image branch's top candidate):
  entropy, top1_prob, log(1 + position), and the visual evidence
  log p(y | image) - log p(y | blank) against several blanks (text_only, black, gray, vcd_noise).
The weights are fitted offline on object words from an evidence probe
(scripts/fit_combined_gate.py) and the threshold is set so the gate fires on a
target share of tokens. When it fires, the step uses VCD against `contrast_blank`.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass

import torch

from .decoding import GenerationResult, StepLog

FEATURES_BASE = ("entropy", "top1_prob", "log_position")


@dataclass
class CombinedGate:
    blanks: list[str]
    features: list[str]
    mean: list[float]
    std: list[float]
    coef: list[float]
    intercept: float
    tau: float

    @classmethod
    def load(cls, path: str) -> "CombinedGate":
        with open(path) as f:
            d = json.load(f)
        return cls(**{k: d[k] for k in ("blanks", "features", "mean", "std", "coef", "intercept", "tau")})

    def score(self, feats: dict[str, float]) -> float:
        z = self.intercept + sum(c * (feats[f] - m) / s for f, m, s, c in zip(self.features, self.mean, self.std, self.coef))
        return 1 / (1 + math.exp(-z))


def step_features(logp_v: torch.Tensor, logp_blanks: dict[str, torch.Tensor], position: int,
                  token: int | None = None) -> dict[str, float]:
    """Signals for `token`, by default the image branch's top candidate."""
    p = logp_v.exp()
    top1 = int(logp_v.argmax()) if token is None else token
    feats = {"entropy": float(-(p * logp_v).sum()), "top1_prob": float(p[top1]), "log_position": math.log1p(position)}
    for b, lpb in logp_blanks.items():
        feats[f"ev_{b}"] = float(logp_v[top1] - lpb[top1])
    return feats


class MultiBranchHF:
    """Real-image branch plus one branch per blank, each with its own KV cache."""

    def __init__(self, model, tokenizer, inputs_v: dict, inputs_blanks: dict[str, dict]):
        from .models import _Branch
        self.tokenizer = tokenizer
        self.inputs_v, self.inputs_blanks = inputs_v, inputs_blanks
        self.v = _Branch(model)
        self.b = {k: _Branch(model) for k in inputs_blanks}
        self.eos_token_ids = {tokenizer.eos_token_id}

    def prefill(self):
        return self.v.prefill(self.inputs_v), {k: br.prefill(self.inputs_blanks[k]) for k, br in self.b.items()}

    def step(self, token_id: int):
        return self.v.step(token_id), {k: br.step(token_id) for k, br in self.b.items()}

    def rollback(self, n_generated: int):
        for br in (self.v, *self.b.values()):
            br.rollback(n_generated)

    def decode(self, ids):
        return self.tokenizer.decode(ids, skip_special_tokens=True).strip()


@torch.no_grad()
def generate_combined(lm, gate: CombinedGate, contrast_blank: str, alpha: float = 1.0, beta: float = 0.1,
                      max_new_tokens: int = 256) -> GenerationResult:
    lv, lbs = lm.prefill()
    res = GenerationResult(token_ids=[])
    for pos in range(max_new_tokens):
        logp_v = torch.log_softmax(lv.float(), -1)
        logp_b = {k: torch.log_softmax(v.float().to(logp_v.device), -1) for k, v in lbs.items()}
        feats = step_features(logp_v, logp_b, pos)
        top1 = int(logp_v.argmax())
        gated = gate.score(feats) > gate.tau
        if gated:
            p_v = logp_v.exp()
            scores = (1 + alpha) * logp_v - alpha * logp_b[contrast_blank]
            scores = scores.masked_fill(p_v < beta * p_v.max(), float("-inf"))
            tok = int(scores.argmax())
        else:
            tok = top1
        res.steps.append(StepLog(token_id=tok, top1_id=top1, top1_prob=feats["top1_prob"], entropy=feats["entropy"],
                                 evidence=feats[f"ev_{contrast_blank}"], gated=gated, changed=tok != top1))
        res.token_ids.append(tok)
        if tok in lm.eos_token_ids:
            break
        lv, lbs = lm.step(tok)
    res.text = lm.decode(res.token_ids)
    return res
