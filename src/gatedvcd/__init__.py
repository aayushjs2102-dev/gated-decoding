"""Visual-evidence gated contrastive decoding for vision-language models."""
from .decoding import MODES, DecodeConfig, GenerationResult, StepLog, choose_token, generate

__all__ = ["MODES", "DecodeConfig", "GenerationResult", "StepLog", "choose_token", "generate"]
__version__ = "0.1.0"
