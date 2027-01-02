"""Cached decoding and rollback on a tiny random InstructBLIP, whose language model is stepped without the image encoder."""
import random

import pytest
import torch

pytest.importorskip("transformers", minversion="5.0")
from transformers import InstructBlipConfig, InstructBlipForConditionalGeneration, LlamaConfig  # noqa: E402

from gatedvcd.combined import MultiBranchHF  # noqa: E402
from gatedvcd.decoding import DecodeConfig, generate  # noqa: E402
from gatedvcd.models import TwoBranchHF  # noqa: E402
from gatedvcd.rewrite import generate_rewrite, random_detector  # noqa: E402

from test_rewrite import CHAIR, WordTok  # noqa: E402

IMG, N_QUERY = 120, 4


@pytest.fixture(scope="module", params=["float32", "float16"])
def blip(request, tmp_path_factory):
    torch.manual_seed(0)
    cfg = InstructBlipConfig(
        vision_config=dict(hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4, image_size=16, patch_size=4),
        qformer_config=dict(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                            encoder_hidden_size=32, max_position_embeddings=64),
        text_config=LlamaConfig(vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=3, num_attention_heads=4,
                                num_key_value_heads=4, max_position_embeddings=256).to_dict(),
        num_query_tokens=N_QUERY, image_token_index=IMG)
    model = InstructBlipForConditionalGeneration(cfg)
    for name, weight in model.named_parameters():       # larger than the default init, so the image visibly changes the output
        if weight.dim() > 1 and not name.startswith("language_model"):
            torch.nn.init.normal_(weight, std=0.3)
    path = tmp_path_factory.mktemp("blip")
    model.save_pretrained(path)     # reload the way load_vlm does, so the dtype rules of from_pretrained apply
    return InstructBlipForConditionalGeneration.from_pretrained(path, dtype=getattr(torch, request.param)).eval()


def inputs(model, seed=0):
    ids = torch.tensor([[IMG] * N_QUERY + [1, 5, 7, 8]])
    pv = torch.randn(1, 3, 16, 16, generator=torch.Generator().manual_seed(seed))
    return {"input_ids": ids, "attention_mask": torch.ones_like(ids), "qformer_input_ids": torch.tensor([[2, 3, 4]]),
            "qformer_attention_mask": torch.ones(1, 3, dtype=torch.long), "pixel_values": pv.to(next(model.vision_model.parameters()).dtype)}


def check(branch, model, inp, token_ids):
    cached = branch.step(token_ids[-1])
    ids = torch.cat([inp["input_ids"], torch.tensor([token_ids])], 1)
    full = model(**{**inp, "input_ids": ids, "attention_mask": torch.ones_like(ids)})
    assert torch.allclose(cached.float(), full.logits[0, -1].float(), atol=1e-4 if cached.dtype == torch.float32 else 2e-2)


@torch.no_grad()
def test_greedy_matches_full_forward_and_sees_the_image(blip):
    inp = inputs(blip)
    lm = TwoBranchHF(blip, WordTok(), inp, {}, eos_token_ids=[-1])
    calls = []
    hook = blip.vision_model.register_forward_hook(lambda *a: calls.append(1))
    r = generate(lm, DecodeConfig(mode="greedy", log_evidence=False, max_new_tokens=8))
    hook.remove()
    assert len(calls) == 1      # the image is encoded once per caption
    lm.v.rollback(7)
    check(lm.v, blip, inp, r.token_ids)
    assert not torch.allclose(blip(**inp).logits, blip(**inputs(blip, 1)).logits)


@torch.no_grad()
@pytest.mark.parametrize("give_up", ["keep", "skip"])
def test_rollback_matches_full_forward(blip, give_up):
    inp = inputs(blip)
    lm = MultiBranchHF(blip, WordTok(), inp, {})
    lm.eos_token_ids = {-1}
    r = generate_rewrite(lm, CHAIR, random_detector(0.6, random.Random(0)), max_new_tokens=15, give_up=give_up)
    assert any(c["flagged"] for c in r.checks)
    check(lm.v, blip, inp, r.token_ids)


def test_real_processor_builds_valid_inputs(blip):
    """vlm_inputs with the real processor class, on a toy vocabulary."""
    from PIL import Image
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import BlipImageProcessor, InstructBlipProcessor, PreTrainedTokenizerFast

    from gatedvcd.models import vlm_inputs

    def tok(**special):
        words = ["<unk>", "<pad>", "please", "describe", "this"]
        t = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="<unk>"))
        t.pre_tokenizer = pre_tokenizers.Whitespace()
        return PreTrainedTokenizerFast(tokenizer_object=t, unk_token="<unk>", pad_token="<pad>", **special)

    processor = InstructBlipProcessor(BlipImageProcessor(size={"height": 16, "width": 16}), tok(), tok(), num_query_tokens=N_QUERY)
    image_id = processor.tokenizer.convert_tokens_to_ids("<image>")
    old, blip.config.image_token_index = blip.config.image_token_index, image_id
    try:
        inp = vlm_inputs(blip, processor, Image.new("RGB", (40, 30)), "please describe this")
        assert inp["input_ids"].tolist() == [[image_id] * N_QUERY + [2, 3, 4]]
        with torch.no_grad():
            assert torch.isfinite(blip(**inp).logits).all()
        blip.config.image_token_index = 99
        with pytest.raises(ValueError):
            vlm_inputs(blip, processor, Image.new("RGB", (40, 30)), "please describe this")
    finally:
        blip.config.image_token_index = old
