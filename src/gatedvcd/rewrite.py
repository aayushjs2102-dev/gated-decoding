"""Block and rewrite: back up when a newly mentioned object looks invented, and continue without it.

Plain greedy decoding runs until an object word is complete. The first time a
caption names an object, a detector scores that word from the statistics of the
step that produced it. If the word is flagged, decoding rolls back to just before
it, blocks its first token at that position and continues from there. The
replacement is scored in the same way. After `max_tries` blocked words at one
position, the least suspicious word tried there is used, so decoding always ends.

Later mentions of an accepted object are not scored: in the probe captions only
5% of repeat mentions are invented, against 27% of first mentions.

Object words come from the CHAIR synonym list, so the method knows which words
the metric checks. That applies equally to the random control.
"""
from __future__ import annotations

import random
import re
from dataclasses import dataclass, field
from typing import Callable

import torch

from .chair import Chair, token_step_for_char
from .combined import CombinedGate, step_features
from .decoding import GenerationResult, StepLog

Detector = Callable[[dict], tuple[float, bool]]  # step features -> (risk, flagged)


def gate_detector(gate: CombinedGate) -> Detector:
    def detect(feats):
        risk = gate.score(feats)
        return risk, risk > gate.tau
    return detect


def random_detector(rate: float, rng: random.Random) -> Detector:
    """Control: flags the same share of words, chosen at random."""
    def detect(feats):
        risk = rng.random()
        return risk, risk < rate
    return detect


@dataclass
class RewriteResult(GenerationResult):
    checks: list[dict] = field(default_factory=list)  # every scored word, in order
    n_forward: int = 0                                # single-token steps run, including discarded ones

    def to_dict(self) -> dict:
        return {**super().to_dict(), "checks": self.checks, "n_forward": self.n_forward}


def finished_mentions(chair: Chair, text: str, final: bool) -> list:
    """Object mentions that further tokens can no longer change.

    The last word may still grow ("car" -> "carpet") and the one before it may
    turn out to start a two-word object ("train" -> "train track"), so a mention
    counts once another complete word or punctuation follows it.
    """
    mentions = chair.mentions(text)
    if final:
        return mentions
    text = re.sub(r"[A-Za-z]+$", "", text).rstrip()   # drop the word still being written
    last = re.search(r"[A-Za-z]+$", text)              # complete, but its successor is not known yet
    end = last.start() if last else len(text)
    return [m for m in mentions if m.char < end]


@torch.no_grad()
def generate_rewrite(lm, chair: Chair, detect: Detector, max_new_tokens: int = 256, max_tries: int = 5) -> RewriteResult:
    logits_v, logits_b = lm.prefill()
    history = [(logits_v, logits_b)]            # history[k] is what token k is chosen from
    ids: list[int] = []
    texts: list[str] = []                       # texts[k] = decode(ids[:k+1])
    steps: list[StepLog] = []
    feats: list[dict] = []
    tried: dict[int, list[tuple[float, int]]] = {}   # position -> (risk, token) already blocked there
    forced: dict[int, int] = {}                      # positions where max_tries was reached
    accepted: dict[int, str] = {}                    # character offset -> accepted object
    res = RewriteResult(token_ids=ids, steps=steps)

    while True:
        k = len(ids)
        logits_v, logits_b = history[k]
        logp_v = torch.log_softmax(logits_v.float(), -1)
        logp_b = {b: torch.log_softmax(v.float().to(logp_v.device), -1) for b, v in logits_b.items()}
        top1 = int(logp_v.argmax())
        if k in forced:
            token = forced[k]
        elif k in tried:
            allowed = logp_v.clone()
            allowed[[t for _, t in tried[k]]] = float("-inf")
            token = int(allowed.argmax())
        else:
            token = top1
        f = step_features(logp_v, logp_b, k, token)
        ids.append(token)
        feats.append(f)
        steps.append(StepLog(token_id=token, top1_id=top1, top1_prob=f["top1_prob"], entropy=f["entropy"],
                             evidence=float("nan"), gated=k in tried, changed=token != top1))
        texts.append(lm.decode(ids))
        done = token in lm.eos_token_ids or len(ids) >= max_new_tokens

        rolled_back = False
        for m in finished_mentions(chair, texts[-1], done):
            if m.char in accepted:
                continue
            pos = token_step_for_char(texts, m.char)
            if pos in forced or m.obj in accepted.values():
                accepted[m.char] = m.obj
                continue
            risk, flagged = detect(feats[pos])
            res.checks.append({"word": m.word, "obj": m.obj, "step": pos, "risk": risk, "flagged": flagged})
            if not flagged:
                accepted[m.char] = m.obj
                continue
            tried.setdefault(pos, []).append((risk, ids[pos]))
            if len(tried[pos]) >= max_tries:
                forced[pos] = min(tried[pos])[1]
            for later in [p for p in tried if p > pos]:
                del tried[later]
                forced.pop(later, None)
            del ids[pos:], texts[pos:], steps[pos:], feats[pos:], history[pos + 1:]
            accepted = {c: o for c, o in accepted.items() if c < m.char}
            lm.rollback(pos)
            rolled_back = True
            break
        if rolled_back:
            continue
        if done:
            break
        history.append(lm.step(token))
        res.n_forward += 1

    res.text = lm.decode(ids)
    return res
