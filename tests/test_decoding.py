import math

import pytest
import torch

from gatedvcd import DecodeConfig, choose_token, generate


def logits(*probs):
    return torch.log(torch.tensor(probs))


def test_greedy_ignores_blank():
    s = choose_token(logits(0.6, 0.3, 0.1), logits(0.6, 0.3, 0.1), DecodeConfig(mode="greedy"))
    assert s.token_id == 0 and not s.gated


def test_evidence_is_log_ratio():
    s = choose_token(logits(0.6, 0.3, 0.1), logits(0.3, 0.3, 0.4), DecodeConfig(mode="greedy"))
    assert s.evidence == pytest.approx(math.log(0.6 / 0.3), abs=1e-5)


def test_evidence_gate_fires_on_confident_prior_token():
    # Image branch is confident in token 0, but the blank image is just as confident:
    # no visual evidence, so the gate fires and VCD picks the image-supported token 1.
    v, b = logits(0.70, 0.28, 0.02), logits(0.85, 0.05, 0.10)
    cfg = DecodeConfig(mode="evidence_gate", tau_evidence=0.5, alpha=1.0, beta=0.1)
    s = choose_token(v, b, cfg)
    assert s.gated and s.token_id == 1 and s.changed
    # The entropy gate sees a confident distribution and stays off.
    s_ent = choose_token(v, b, DecodeConfig(mode="entropy_gate", tau_entropy=0.8))
    assert not s_ent.gated and s_ent.token_id == 0


def test_evidence_gate_passes_supported_token():
    v, b = logits(0.8, 0.1, 0.1), logits(0.2, 0.4, 0.4)
    s = choose_token(v, b, DecodeConfig(mode="evidence_gate", tau_evidence=0.5))
    assert not s.gated and s.token_id == 0


def test_plausibility_constraint_blocks_tail_tokens():
    # Token 2 has a huge contrast but p_v(2) < beta * max p_v, so VCD may not pick it.
    v, b = logits(0.90, 0.09, 0.01), logits(0.90, 0.09, 1e-6)
    s = choose_token(v, b, DecodeConfig(mode="vcd", alpha=5.0, beta=0.1))
    assert s.token_id != 2


class FakeLM:
    """Scripted two-branch LM: returns fixed logits per step."""
    eos_token_ids = {2}

    def __init__(self, seq_v, seq_b):
        self.seq_v, self.seq_b, self.t, self.blank_calls = seq_v, seq_b, 0, 0

    def _out(self, need_blank):
        self.blank_calls += need_blank
        return self.seq_v[self.t], (self.seq_b[self.t] if need_blank else None)

    def prefill(self, need_blank):
        return self._out(need_blank)

    def step(self, token_id, need_blank):
        self.t += 1
        return self._out(need_blank)

    def decode(self, ids):
        return " ".join(map(str, ids))


def test_generate_stops_at_eos_and_logs():
    v = [logits(0.7, 0.2, 0.1), logits(0.1, 0.1, 0.8)]
    b = [logits(0.7, 0.2, 0.1), logits(0.1, 0.1, 0.8)]
    res = generate(FakeLM(v, b), DecodeConfig(mode="evidence_gate", tau_evidence=0.1, max_new_tokens=5))
    assert res.token_ids[-1] == 2 and len(res.steps) == 2
    assert res.gate_rate == 1.0  # identical branches -> zero evidence -> always gated


def test_greedy_without_logging_skips_blank_branch():
    v = [logits(0.1, 0.1, 0.8)]
    lm = FakeLM(v, v)
    generate(lm, DecodeConfig(mode="greedy", log_evidence=False))
    assert lm.blank_calls == 0


def test_bad_mode():
    with pytest.raises(ValueError):
        DecodeConfig(mode="nope")
