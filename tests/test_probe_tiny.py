"""Run the multi-blank evidence probe end to end on a tiny random LLaVA with a fake processor."""
import importlib.util
import os

import pytest
import torch
from PIL import Image

pytest.importorskip("transformers")
from transformers import BatchFeature  # noqa: E402

from test_llava_tiny import IMAGE_TOKEN, N_IMG_TOKENS, model  # noqa: E402,F401

spec = importlib.util.spec_from_file_location("probe", os.path.join(os.path.dirname(__file__), "..", "scripts", "evidence_probe.py"))
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


class FakeTok:
    eos_token_id = 2

    def __call__(self, text, return_tensors="pt"):
        ids = torch.tensor([[1, 5, 6, 7]])
        return BatchFeature({"input_ids": ids, "attention_mask": torch.ones_like(ids)})

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(map(str, ids))


class FakeProcessor:
    tokenizer = FakeTok()

    def __call__(self, images, text, return_tensors="pt"):
        ids = torch.tensor([[1, 5] + [IMAGE_TOKEN] * N_IMG_TOKENS + [6, 7]])
        px = torch.tensor(list(images.convert("RGB").resize((32, 32)).getdata()), dtype=torch.float32)
        px = (px.T.reshape(1, 3, 32, 32) / 127.5) - 1
        return BatchFeature({"input_ids": ids, "attention_mask": torch.ones_like(ids), "pixel_values": px})


def test_probe_runs_all_blanks(model):  # noqa: F811
    img = Image.new("RGB", (40, 40), (200, 30, 30))
    ids, steps = probe.probe_one(model, FakeProcessor(), img, ["text_only", "black", "zeros", "vcd_noise"], 4, 0)
    assert len(ids) == len(steps) == 4
    assert set(steps[0]["evidence"]) == {"text_only", "black", "zeros", "vcd_noise"}
    assert all(isinstance(v, float) for v in steps[-1]["evidence"].values())
