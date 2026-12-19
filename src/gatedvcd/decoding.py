"""Two-branch decoding: plain greedy, VCD, entropy-gated VCD, and evidence-gated VCD.

Every mode runs the same loop so that only the switch differs between methods.

At each step we have two next-token distributions:
  * p_v : the model conditioned on the real image
  * p_b : the model conditioned on a blank / corrupted image

Visual evidence for a candidate token y is

    evidence(y) = log p_v(y) - log p_b(y)

i.e. how much the real image raised the token's log-probability over the blank
image. If the image's top candidate has low evidence, the token is probably
coming from the language prior, so we switch on the VCD correction:

    s(y) = (1 + alpha) * log p_v(y) - alpha * log p_b(y)

restricted to the adaptive plausibility set {y : p_v(y) >= beta * max p_v}.
(Log-probs and raw logits give the same argmax and softmax here, because the
per-branch normaliser is a constant shift across tokens.)
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Protocol

import torch

MODES = ("greedy", "vcd", "entropy_gate", "evidence_gate")


@dataclass
class DecodeConfig:
    mode: str = "evidence_gate"
    alpha: float = 1.0          # VCD contrast strength
    beta: float = 0.1           # VCD adaptive plausibility cut-off
    tau_evidence: float = 1.0   # gate fires when evidence(top1) < tau_evidence (nats)
    tau_entropy: float = 2.0    # gate fires when entropy(p_v) > tau_entropy (nats)
    max_new_tokens: int = 64
    do_sample: bool = False
    temperature: float = 1.0
    seed: int = 0
    log_evidence: bool = True   # in greedy mode, still run the blank branch to log evidence (no effect on output)

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {self.mode!r}")


@dataclass
class StepLog:
    token_id: int
    top1_id: int          # argmax of p_v before any correction
    top1_prob: float      # p_v(top1): the model's confidence
    entropy: float        # H(p_v) in nats
    evidence: float       # log p_v(top1) - log p_b(top1), NaN in greedy mode
    gated: bool           # was VCD applied at this step?
    changed: bool         # did the correction change the chosen token?


@dataclass
class GenerationResult:
    token_ids: list[int]
    text: str = ""
    steps: list[StepLog] = field(default_factory=list)

    @property
    def gate_rate(self) -> float:
        return sum(s.gated for s in self.steps) / max(len(self.steps), 1)

    def to_dict(self) -> dict:
        return {"text": self.text, "token_ids": self.token_ids,
                "gate_rate": self.gate_rate, "steps": [asdict(s) for s in self.steps]}


class TwoBranchLM(Protocol):
    """What the decoding loop needs from a model wrapper.

    `prefill` encodes the prompt for both branches and returns the last-position
    logits for each, shape [vocab]. `step` feeds one new token to both branches
    (to the blank branch only if `need_blank`) and returns the next logits.
    """
    eos_token_ids: set[int]

    def prefill(self, need_blank: bool) -> tuple[torch.Tensor, torch.Tensor | None]: ...
    def step(self, token_id: int, need_blank: bool) -> tuple[torch.Tensor, torch.Tensor | None]: ...
    def decode(self, token_ids: list[int]) -> str: ...


def choose_token(logits_v: torch.Tensor, logits_b: torch.Tensor | None,
                 cfg: DecodeConfig, generator: torch.Generator | None = None) -> StepLog:
    """Pure function: pick the next token from the two branches' logits."""
    logp_v = torch.log_softmax(logits_v.float(), dim=-1)
    p_v = logp_v.exp()
    top1 = int(torch.argmax(logp_v))
    entropy = float(-(p_v * logp_v).sum())

    if logits_b is not None:
        logp_b = torch.log_softmax(logits_b.float().to(logp_v.device), dim=-1)
        evidence = float(logp_v[top1] - logp_b[top1])
    else:
        logp_b, evidence = None, float("nan")

    if cfg.mode == "greedy":
        gated = False
    elif cfg.mode == "vcd":
        gated = True
    elif cfg.mode == "entropy_gate":
        gated = entropy > cfg.tau_entropy
    else:  # evidence_gate
        gated = evidence < cfg.tau_evidence

    if gated:
        if logp_b is None:
            raise ValueError("gated step needs blank-branch logits")
        scores = (1 + cfg.alpha) * logp_v - cfg.alpha * logp_b
        implausible = p_v < cfg.beta * p_v.max()
        scores = scores.masked_fill(implausible, float("-inf"))
    else:
        scores = logp_v

    if cfg.do_sample:
        probs = torch.softmax(scores / cfg.temperature, dim=-1)
        token = int(torch.multinomial(probs, 1, generator=generator))
    else:
        token = int(torch.argmax(scores))

    return StepLog(token_id=token, top1_id=top1, top1_prob=float(p_v[top1]),
                   entropy=entropy, evidence=evidence, gated=gated, changed=token != top1)


@torch.no_grad()
def generate(lm: TwoBranchLM, cfg: DecodeConfig) -> GenerationResult:
    """Decode one sequence (batch size 1).

    The blank branch runs at every step in all non-greedy modes, including the
    entropy gate. That keeps compute identical across gated methods and lets us
    log evidence for every token, which the analysis needs. A deployment of the
    entropy gate could skip the blank pass on ungated steps.
    """
    need_blank = cfg.mode != "greedy" or cfg.log_evidence
    gen = torch.Generator().manual_seed(cfg.seed) if cfg.do_sample else None
    logits_v, logits_b = lm.prefill(need_blank)
    result = GenerationResult(token_ids=[])
    for _ in range(cfg.max_new_tokens):
        log = choose_token(logits_v, logits_b, cfg, gen)
        result.steps.append(log)
        result.token_ids.append(log.token_id)
        if log.token_id in lm.eos_token_ids:
            break
        logits_v, logits_b = lm.step(log.token_id, need_blank)
    result.text = lm.decode(result.token_ids)
    return result
