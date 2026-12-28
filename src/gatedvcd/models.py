"""Hugging Face model wrappers that expose the two-branch interface used by `decoding.generate`.

Each branch keeps its own KV cache, so after the prompt is encoded every decoding
step is one single-token forward pass per branch.
"""
from __future__ import annotations

import inspect

import torch
from PIL import Image

from .blank import IMAGE_BLANKS, TEXT_BLANKS, blank_pixel_values, make_blank_image

LLAVA_15_7B = "llava-hf/llava-1.5-7b-hf"
POPE_SUFFIX = " Answer the question using a single word or phrase."


def load_llava(model_id: str = LLAVA_15_7B, dtype=torch.float16, device_map="auto"):
    """Load LLaVA-1.5 in full fp16 (not 4-bit: quantisation shifts the probabilities the gate measures)."""
    from transformers import AutoProcessor, LlavaForConditionalGeneration

    try:
        model = LlavaForConditionalGeneration.from_pretrained(model_id, dtype=dtype, device_map=device_map)
    except TypeError:  # older transformers used `torch_dtype`
        model = LlavaForConditionalGeneration.from_pretrained(model_id, torch_dtype=dtype, device_map=device_map)
    model.eval()
    processor = AutoProcessor.from_pretrained(model_id)
    return model, processor


def llava_prompt(question: str, with_image: bool = True) -> str:
    return f"USER: <image>\n{question} ASSISTANT:" if with_image else f"USER: {question} ASSISTANT:"


class _Branch:
    """One forward stream with its own KV cache. Handles the transformers 4.x
    (`past_key_values`) and 5.x (`cache`) spellings of the cache argument."""

    def __init__(self, model):
        self.model = model
        params = inspect.signature(model.forward).parameters
        self.cache_kw = "past_key_values" if "past_key_values" in params else "cache"
        self.cache = None
        self.attention_mask = None

    def prefill(self, inputs: dict) -> torch.Tensor:
        self.attention_mask = inputs["attention_mask"]
        out = self.model(**inputs, use_cache=True)
        self.cache = getattr(out, "past_key_values", None) or getattr(out, "cache", None)
        self.prompt_len = self.cache.get_seq_length()
        self.prompt_mask_len = self.attention_mask.shape[1]
        return out.logits[0, -1]

    def rollback(self, n_generated: int) -> None:
        """Forget everything after the first `n_generated` generated tokens."""
        extra = self.cache.get_seq_length() - (self.prompt_len + n_generated)
        if extra > 0:
            self.cache.crop(-extra)     # a negative count works on transformers 4.x and 5.x; an absolute length does not
        self.attention_mask = self.attention_mask[:, : self.prompt_mask_len + n_generated]

    def step(self, token_id: int) -> torch.Tensor:
        dev = self.attention_mask.device
        ids = torch.tensor([[token_id]], device=dev)
        self.attention_mask = torch.cat([self.attention_mask, torch.ones((1, 1), dtype=self.attention_mask.dtype, device=dev)], dim=1)
        out = self.model(input_ids=ids, attention_mask=self.attention_mask, use_cache=True, **{self.cache_kw: self.cache})
        self.cache = getattr(out, "past_key_values", None) or getattr(out, "cache", None)
        return out.logits[0, -1]


class TwoBranchHF:
    """Two-branch wrapper around any HF causal VLM, given already-processed inputs.

    `inputs_v` / `inputs_b` are the processor outputs for the real and blank image
    (same text, so the prompts line up token for token).
    """

    def __init__(self, model, tokenizer, inputs_v: dict, inputs_b: dict, eos_token_ids=None):
        self.model, self.tokenizer = model, tokenizer
        self.inputs_v, self.inputs_b = inputs_v, inputs_b
        self.v, self.b = _Branch(model), _Branch(model)
        eos = eos_token_ids if eos_token_ids is not None else tokenizer.eos_token_id
        self.eos_token_ids = set(eos if isinstance(eos, (list, tuple, set)) else [eos])

    def prefill(self, need_blank: bool):
        lv = self.v.prefill(self.inputs_v)
        lb = self.b.prefill(self.inputs_b) if need_blank else None
        return lv, lb

    def step(self, token_id: int, need_blank: bool):
        lv = self.v.step(token_id)
        lb = self.b.step(token_id) if need_blank else None
        return lv, lb

    def decode(self, token_ids):
        return self.tokenizer.decode(token_ids, skip_special_tokens=True).strip()


def llava_inputs(model, processor, image: Image.Image, question: str, blank: str | None = None,
                 seed: int = 0, inputs_v: dict | None = None) -> dict:
    """Processor outputs for the real image (blank=None) or for one blank variant."""
    device = model.device
    dtype = next(model.parameters()).dtype
    image = image.convert("RGB")

    def proc(img):
        inp = processor(images=img, text=llava_prompt(question), return_tensors="pt").to(device)
        inp["pixel_values"] = inp["pixel_values"].to(dtype)
        return dict(inp)

    if blank is None:
        return proc(image)
    if blank in TEXT_BLANKS:
        return dict(processor.tokenizer(llava_prompt(question, with_image=False), return_tensors="pt").to(device))
    if blank in IMAGE_BLANKS:
        return proc(make_blank_image(image, blank, seed))
    inputs_v = inputs_v if inputs_v is not None else proc(image)
    out = dict(inputs_v)
    out["pixel_values"] = blank_pixel_values(inputs_v["pixel_values"], blank, seed)
    return out


def llava_two_branch(model, processor, image: Image.Image, question: str,
                     blank: str = "black", seed: int = 0) -> TwoBranchHF:
    inputs_v = llava_inputs(model, processor, image, question)
    inputs_b = llava_inputs(model, processor, image, question, blank, seed, inputs_v)
    return TwoBranchHF(model, processor.tokenizer, inputs_v, inputs_b)
