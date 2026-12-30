"""Access to LSVD's released code and the two packages it imports, fetched into third_party/
by scripts/get_third_party.sh.

None of them is installed into the environment: LLaVA's own metadata pins torch
2.1.2, and VLMEvalKit's requirements reach far beyond what is used here. They are
put on sys.path instead, in this order: LLaVA (the `llava` package), VLMEvalKit
(`vlmeval`), and LSVD's `fake_quant/` directory, whose modules import each other
as the top-level package `utils` and whose entry points are `main_<family>.py`.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
THIRD_PARTY = ROOT / "third_party"
LSVD_DIR = THIRD_PARTY / "LSVD"
FAKE_QUANT = LSVD_DIR / "fake_quant"

# LSVD's model keys (scripts/lsvd/fp16.sh): entry point, Hugging Face id, model-specific flags.
MODELS = {
    "smolvlm": ("main_smolvlm", "HuggingFaceTB/SmolVLM-Instruct", ["--label_mode", "qa-qa"]),
    "qwen2vl_7b": ("main_qwen2vl", "Qwen/Qwen2-VL-7B-Instruct", ["--label_mode", "qa-qa"]),
    "qwen25vl_7b": ("main_qwen2vl", "Qwen/Qwen2.5-VL-7B-Instruct", ["--label_mode", "qa-qa"]),   # not in LSVD's paper
    "llava15_7b": ("main_llava", "liuhaotian/llava-v1.5-7b", []),
    "llavanext_7b": ("main_llava_next", "llava-hf/llava-v1.6-vicuna-7b-hf", ["--label_mode", "qa-qa"]),
    "llavanext_13b": ("main_llava_next", "llava-hf/llava-v1.6-vicuna-13b-hf", ["--label_mode", "qa-qa"]),
}
FAMILY = {
    "smolvlm": "smolvlm",
    "qwen2vl_7b": "qwen2vl",
    "qwen25vl_7b": "qwen2vl",
    "llava15_7b": "llava15",
    "llavanext_7b": "llavanext",
    "llavanext_13b": "llavanext",
}


def setup_paths() -> None:
    for p in (THIRD_PARTY / "LLaVA", THIRD_PARTY / "VLMEvalKit", FAKE_QUANT):
        s = str(p)
        if s not in sys.path:
            sys.path.insert(0, s)


def module(name: str):
    """An LSVD module by the name its own code imports it under (`utils.<name>` or `main_<family>`)."""
    setup_paths()
    return importlib.import_module(name)
