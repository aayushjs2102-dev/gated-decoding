import json
import math

import torch

from gatedvcd.combined import CombinedGate, generate_combined, step_features


def test_step_features_and_score(tmp_path):
    lv = torch.log_softmax(torch.tensor([2.0, 1.0, 0.0]), -1)
    lb = {"black": torch.log_softmax(torch.tensor([0.0, 1.0, 2.0]), -1)}
    f = step_features(lv, lb, position=9)
    assert abs(f["log_position"] - math.log(10)) < 1e-9
    assert f["ev_black"] > 0
    g = {"blanks": ["black"], "features": ["entropy", "top1_prob", "log_position", "ev_black"],
         "mean": [0, 0, 0, 0], "std": [1, 1, 1, 1], "coef": [0, 0, 0, -1.0], "intercept": 0.0, "tau": 0.5}
    p = tmp_path / "g.json"
    p.write_text(json.dumps(g))
    gate = CombinedGate.load(str(p))
    assert gate.score(f) < 0.5                       # positive evidence -> low suspicion
    assert gate.score({**f, "ev_black": -3}) > 0.5   # negative evidence -> fires


class FakeMulti:
    eos_token_ids = {2}

    def __init__(self):
        self.t = 0
        self.v = [torch.log(torch.tensor([0.6, 0.35, 0.05])), torch.log(torch.tensor([0.05, 0.05, 0.9]))]
        self.b = [torch.log(torch.tensor([0.9, 0.05, 0.05])), torch.log(torch.tensor([0.05, 0.05, 0.9]))]

    def prefill(self):
        return self.v[0], {"black": self.b[0], "vcd_noise": self.b[0]}

    def step(self, tok):
        self.t += 1
        return self.v[self.t], {"black": self.b[self.t], "vcd_noise": self.b[self.t]}

    def decode(self, ids):
        return str(ids)


def test_generate_combined_gates_and_corrects():
    gate = CombinedGate(blanks=["black", "vcd_noise"], features=["ev_black"], mean=[0], std=[1], coef=[-5.0],
                        intercept=0.0, tau=0.5)
    res = generate_combined(FakeMulti(), gate, contrast_blank="vcd_noise", alpha=1.0, beta=0.1, max_new_tokens=5)
    assert res.steps[0].gated and res.steps[0].token_id == 1   # blank prefers token 0, so VCD picks token 1
    assert res.token_ids[-1] == 2
