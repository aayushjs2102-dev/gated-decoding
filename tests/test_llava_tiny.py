"""CPU smoke test: a tiny randomly initialised LLaVA, run through the real HF code path.

Checks that the cached single-token steps give the same logits as re-running the
full sequence, so the KV-cache handling in TwoBranchHF is correct.
"""
import pytest
import torch

transformers = pytest.importorskip("transformers")
from transformers import CLIPVisionConfig, LlamaConfig, LlavaConfig, LlavaForConditionalGeneration  # noqa: E402

from gatedvcd import DecodeConfig, generate  # noqa: E402
from gatedvcd.blank import blank_pixel_values  # noqa: E402
from gatedvcd.models import TwoBranchHF  # noqa: E402

IMAGE_TOKEN = 99
N_IMG_TOKENS = 4  # (32 / 16) ** 2 patches, CLS dropped


class Tok:
    eos_token_id = 2

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(map(str, ids))


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    vis = CLIPVisionConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                           image_size=32, patch_size=16, projection_dim=32)
    txt = LlamaConfig(vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=128)
    cfg = LlavaConfig(vision_config=vis, text_config=txt, image_token_index=IMAGE_TOKEN,
                      vision_feature_layer=-2, vision_feature_select_strategy="default")
    return LlavaForConditionalGeneration(cfg).eval()


def make_inputs(pixel_values):
    ids = torch.tensor([[1, 5, 6] + [IMAGE_TOKEN] * N_IMG_TOKENS + [7, 8, 9]])
    return {"input_ids": ids, "attention_mask": torch.ones_like(ids), "pixel_values": pixel_values}


@torch.no_grad()
def test_cached_steps_match_full_forward(model):
    pv = torch.randn(1, 3, 32, 32)
    inp_v, inp_b = make_inputs(pv), make_inputs(blank_pixel_values(pv, "zeros"))
    lm = TwoBranchHF(model, Tok(), inp_v, inp_b, eos_token_ids=[-1])
    res = generate(lm, DecodeConfig(mode="evidence_gate", tau_evidence=0.0, max_new_tokens=5))
    assert len(res.token_ids) == 5

    # Recompute the last step without any cache; evidence must match.
    prefix = res.token_ids[:-1]
    ids_v = torch.cat([inp_v["input_ids"], torch.tensor([prefix])], dim=1)
    ids_b = torch.cat([inp_b["input_ids"], torch.tensor([prefix])], dim=1)
    lv = model(input_ids=ids_v, attention_mask=torch.ones_like(ids_v), pixel_values=inp_v["pixel_values"]).logits[0, -1]
    lb = model(input_ids=ids_b, attention_mask=torch.ones_like(ids_b), pixel_values=inp_b["pixel_values"]).logits[0, -1]
    lpv, lpb = torch.log_softmax(lv, -1), torch.log_softmax(lb, -1)
    top1 = int(lpv.argmax())
    last = res.steps[-1]
    assert last.top1_id == top1
    assert last.evidence == pytest.approx(float(lpv[top1] - lpb[top1]), abs=1e-4)


@torch.no_grad()
def test_all_modes_run(model):
    pv = torch.randn(1, 3, 32, 32)
    for mode in ("greedy", "vcd", "entropy_gate", "evidence_gate"):
        lm = TwoBranchHF(model, Tok(), make_inputs(pv), make_inputs(blank_pixel_values(pv, "vcd_noise")), eos_token_ids=[-1])
        res = generate(lm, DecodeConfig(mode=mode, max_new_tokens=3))
        assert len(res.steps) == 3
