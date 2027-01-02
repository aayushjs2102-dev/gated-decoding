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
QWEN3_VL_8B = "Qwen/Qwen3-VL-8B-Instruct"
INSTRUCTBLIP_7B = "Salesforce/instructblip-vicuna-7b"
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


def is_instructblip(model) -> bool:
    return getattr(getattr(model, "config", None), "model_type", None) == "instructblip"


class _Branch:
    """One forward stream with its own KV cache. Handles the transformers 4.x
    (`past_key_values`) and 5.x (`cache`) spellings of the cache argument."""

    def __init__(self, model):
        self.model = model
        # InstructBLIP re-encodes the image on every call, so after the prompt only its language model is run.
        self.step_model = model.language_model if is_instructblip(model) else model
        params = inspect.signature(self.step_model.forward).parameters
        # Qwen-VL derives the new token's 3D position from the cache length, and from the whole mask (wrongly, for a
        # single new token) if one is passed. Our prompts have no padding, so the mask carries no information.
        self.pass_mask = not hasattr(getattr(model, "model", None), "rope_deltas")
        self.cache_kw = "past_key_values" if "past_key_values" in params else "cache"
        self.cache = None
        self.attention_mask = None

    @staticmethod
    def _check(logits):
        if not torch.isfinite(logits).all():
            raise FloatingPointError("the model returned NaN or inf: this precision does not work here, try --dtype bfloat16")

    def prefill(self, inputs: dict) -> torch.Tensor:
        self.attention_mask = inputs["attention_mask"]
        out = self.model(**inputs, use_cache=True)
        self._check(out.logits[0, -1])
        out = getattr(out, "language_model_outputs", None) or out       # InstructBLIP nests the cache here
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
        out = self.step_model(input_ids=ids, attention_mask=self.attention_mask if self.pass_mask else None, use_cache=True, **{self.cache_kw: self.cache})
        self.cache = getattr(out, "past_key_values", None) or getattr(out, "cache", None)
        self._check(out.logits[0, -1])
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


def is_llava(model_id: str) -> bool:
    return "llava-1.5" in model_id.lower()


def load_vlm(model_id: str, dtype: str = "float16", device_map="auto"):
    """Load any Hugging Face image-text chat model for plain and rewrite decoding."""
    torch_dtype = getattr(torch, dtype)
    if is_llava(model_id):
        return load_llava(model_id, torch_dtype, device_map)
    from transformers import AutoModelForImageTextToText

    model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=torch_dtype, device_map=device_map)
    model.eval()
    return model, load_processor(model, model_id)


def load_processor(model, model_id: str):
    from transformers import AutoProcessor, InstructBlipProcessor

    # InstructBLIP's repository names the video processor class by mistake, and AutoProcessor follows it.
    return (InstructBlipProcessor if is_instructblip(model) else AutoProcessor).from_pretrained(model_id)


def vlm_inputs(model, processor, image: Image.Image, question: str) -> dict:
    """Processor outputs for one image and question, using the model's own chat template.

    InstructBLIP has no template: its papers and VCD-style evaluations feed it the bare question."""
    if is_instructblip(model):
        inputs = processor(images=image.convert("RGB"), text=question, return_tensors="pt").to(model.device)
        if not (inputs["input_ids"] == model.config.image_token_id).sum() == model.config.num_query_tokens:
            raise ValueError("the prompt does not hold one placeholder per image query token: processor and model config disagree")
        inputs["pixel_values"] = inputs["pixel_values"].to(next(model.vision_model.parameters()).dtype)
        return dict(inputs)
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(images=[image.convert("RGB")], text=[text], return_tensors="pt").to(model.device)
    inputs["pixel_values"] = inputs["pixel_values"].to(next(model.parameters()).dtype)
    return dict(inputs)


def eos_ids(model, tokenizer) -> set[int]:
    """Every token that ends a reply (chat models often have more than the tokenizer's single eos)."""
    eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    eos = eos if isinstance(eos, (list, tuple)) else [eos]
    return {int(e) for e in [*eos, tokenizer.eos_token_id] if e is not None}
