"""Cached decoding and rollback on a tiny random Qwen3-VL, which uses 3D positions and deepstack image features."""
import random

import pytest
import torch

pytest.importorskip("transformers", minversion="4.57")
from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration  # noqa: E402

from gatedvcd.combined import MultiBranchHF  # noqa: E402
from gatedvcd.decoding import DecodeConfig, generate  # noqa: E402
from gatedvcd.models import TwoBranchHF, eos_ids  # noqa: E402
from gatedvcd.rewrite import generate_rewrite, random_detector  # noqa: E402

from test_rewrite import CHAIR, WordTok  # noqa: E402

IMG, VSTART, VEND = 120, 121, 122


@pytest.fixture(scope="module")
def qwen():
    torch.manual_seed(0)
    cfg = Qwen3VLConfig(
        text_config=dict(vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=3, num_attention_heads=4,
                         num_key_value_heads=2, head_dim=8, max_position_embeddings=256,
                         rope_scaling={"rope_type": "default", "mrope_section": [2, 1, 1], "mrope_interleaved": True}),
        vision_config=dict(depth=2, hidden_size=32, intermediate_size=64, num_heads=4, patch_size=4, spatial_merge_size=2,
                           temporal_patch_size=2, out_hidden_size=32, num_position_embeddings=16, deepstack_visual_indexes=[0]),
        image_token_id=IMG, vision_start_token_id=VSTART, vision_end_token_id=VEND, video_token_id=123)
    return Qwen3VLForConditionalGeneration(cfg).eval()


def inputs():
    ids = torch.tensor([[1, 5, VSTART] + [IMG] * 6 + [VEND, 7, 8]])         # 4 x 6 patches, merged 2 x 2
    return {"input_ids": ids, "attention_mask": torch.ones_like(ids), "pixel_values": torch.randn(24, 3 * 2 * 4 * 4),
            "image_grid_thw": torch.tensor([[1, 4, 6]]), "mm_token_type_ids": (ids == IMG).int()}


def check(branch, model, inp, token_ids):
    cached = branch.step(token_ids[-1])
    ids = torch.cat([inp["input_ids"], torch.tensor([token_ids])], 1)
    full = model(**{**inp, "input_ids": ids, "attention_mask": torch.ones_like(ids), "mm_token_type_ids": (ids == IMG).int()})
    assert torch.allclose(cached, full.logits[0, -1], atol=1e-4)


@torch.no_grad()
def test_greedy_matches_full_forward(qwen):
    inp = inputs()
    lm = TwoBranchHF(qwen, WordTok(), inp, {}, eos_token_ids=[-1])
    r = generate(lm, DecodeConfig(mode="greedy", log_evidence=False, max_new_tokens=8))
    lm.v.rollback(7)      # generate() has already fed the last token
    check(lm.v, qwen, inp, r.token_ids)


@torch.no_grad()
@pytest.mark.parametrize("give_up", ["keep", "skip"])
def test_rollback_matches_full_forward(qwen, give_up):
    inp = inputs()
    lm = MultiBranchHF(qwen, WordTok(), inp, {})
    lm.eos_token_ids = {-1}
    r = generate_rewrite(lm, CHAIR, random_detector(0.6, random.Random(0)), max_new_tokens=15, give_up=give_up)
    assert any(c["flagged"] for c in r.checks)
    check(lm.v, qwen, inp, r.token_ids)


def test_all_eos_tokens_are_used(qwen):
    qwen.generation_config.eos_token_id = [3, 4]
    assert eos_ids(qwen, WordTok()) == {2, 3, 4}
