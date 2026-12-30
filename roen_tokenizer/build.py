# File: roen_tokenizer/build.py
"""Romanian + English byte-level BPE (or Unigram) tokenizer.

What is taken from where:
- byte-level BPE, no byte fallback, no coverage cut-off (rai, Qwen, GPT-OSS): every
  character, including capital comma-below S/T, A-breve and A-circumflex, is learnable;
- NFC + cedilla -> comma-below inside the tokenizer (rai): old-style ş/ţ input is
  mapped at encode time, not only in the data pipeline (Neurograf lacks this);
- one digit per token (Salamandra, rai);
- one leading punctuation mark may attach to letters (Llama 3 / rai), so Romanian
  clitics such as -a, -o, -un, -și become tokens (Salamandra splits them);
- case-aware splitting with English contractions (GPT-OSS o200k, variant "o200k"):
  CamelCase and ALL-CAPS runs split into cased pieces, combining marks kept in words;
- whitespace runs learned as tokens, so layout-heavy legal text stays cheap (Salamandra
  hard-codes runs; here the regex keeps them as pre-tokens and BPE learns them);
- 128 special tokens pinned to IDs 0..127: document, ChatML, tools, reasoning, FIM,
  vision, reserved (rai);
- Romanian-heavy sample (70% by characters), not uniform across languages (the main
  Salamandra lesson), with web text rather than only parallel sentences.
"""

from __future__ import annotations

import json
from pathlib import Path

from tokenizers import Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers

CEDILLA_TO_COMMA = {"\u015f": "\u0219", "\u015e": "\u0218", "\u0163": "\u021b", "\u0162": "\u021a"}

PATTERNS = {
    # rai / Llama 3 without English contractions, one digit per token.
    "rai": (
        r"[^\r\n\p{L}\p{N}]?\p{L}+"
        r"|\p{N}"
        r"| ?[^\s\p{L}\p{N}]+[\r\n]*"
        r"|\s*[\r\n]+"
        r"|\s+(?!\S)"
        r"|\s+"
    ),
    # GPT-OSS o200k structure (case-aware, contractions, combining marks), one digit per token.
    "o200k": (
        r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
        r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
        r"|\p{N}"
        r"| ?[^\s\p{L}\p{N}]+[\r\n/]*"
        r"|\s*[\r\n]+"
        r"|\s+(?!\S)"
        r"|\s+"
    ),
}
# Same as "o200k" but numbers split into groups of up to three digits (GPT-4o / Llama 3 style):
# fewer tokens on numeric text, less regular arithmetic.
PATTERNS["o200k-d3"] = PATTERNS["o200k"].replace(r"|\p{N}|", r"|\p{N}{1,3}|", 1)

NAMED_SPECIAL_TOKENS = [
    "<|begin_of_text|>", "<|end_of_text|>", "<|pad|>",
    "<|im_start|>", "<|im_end|>",
    "<tools>", "</tools>", "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>",
    "<think>", "</think>",
    "<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>", "<|fim_pad|>", "<|repo_name|>", "<|file_sep|>",
    "<|vision_start|>", "<|vision_end|>", "<|image_pad|>",
]
N_SPECIAL = 128


def special_tokens() -> list[str]:
    return NAMED_SPECIAL_TOKENS + [f"<|reserved_{i}|>" for i in range(N_SPECIAL - len(NAMED_SPECIAL_TOKENS))]


PUA_RANGE = r"\x{F0000}-\x{FFFFD}"  # Supplementary Private Use Area-A: one code point per clitic unit


def with_pua_units(pattern: str) -> str:
    """The pre-tokenizer pattern with every Private Use Area-A code point as its own piece, never
    joined to the letters or punctuation around it (clitic units in code-point form)."""
    out = pattern.replace(r"[^\r\n\p{L}\p{N}]?", rf"[^\r\n\p{{L}}\p{{N}}{PUA_RANGE}]?")
    out = out.replace(r" ?[^\s\p{L}\p{N}]+", rf" ?[^\s\p{{L}}\p{{N}}{PUA_RANGE}]+")
    return rf"[{PUA_RANGE}]|" + out


NORMALIZERS = ("ro", "nfc", "none")
MODELS = ("bpe", "unigram")


def build_tokenizer(pattern: str = "o200k", normalizer: str = "ro", model: str = "bpe",
                    pua_units: bool = False) -> Tokenizer:
    """An untrained tokenizer with the normalizer and pre-tokenizer described above.

    normalizer: "ro"   NFC + cedilla -> comma-below (Romanian; changes Turkish/Azerbaijani s-cedilla too)
                "nfc"  NFC only
                "none" no normalization: every input string round-trips byte for byte
    model: "bpe" or "unigram". Both share the normalizer, pre-tokenizer, byte-level alphabet and
           decoder, so a comparison between them isolates the segmentation algorithm.
    pua_units: isolate Private Use Area-A code points (clitic units, clitics.Inventory codepoints).
    """
    if normalizer not in NORMALIZERS:
        raise ValueError(f"normalizer must be one of {NORMALIZERS}")
    if model not in MODELS:
        raise ValueError(f"model must be one of {MODELS}")
    tok = Tokenizer(models.BPE(byte_fallback=False) if model == "bpe" else models.Unigram())
    if normalizer == "ro":
        one_round = [normalizers.NFC()] + [normalizers.Replace(a, b) for a, b in CEDILLA_TO_COMMA.items()]
        tok.normalizer = normalizers.Sequence(one_round * 2)
    elif normalizer == "nfc":
        tok.normalizer = normalizers.NFC()
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(with_pua_units(PATTERNS[pattern]) if pua_units else PATTERNS[pattern]),
                             behavior="isolated"),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    tok.decoder = decoders.ByteLevel()
    return tok


CHAT_TEMPLATE = (
    "{% for message in messages %}"
    "{{ '<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>' + '\\n' }}"
    "{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}"
)


def write_hf_config(out_dir: Path, model_max_length: int = 4096) -> None:
    """tokenizer_config.json + special_tokens_map.json so transformers loads the tokenizer
    with BOS/EOS/PAD and a ChatML chat template. No BOS is added automatically."""
    specials = special_tokens()
    added = {
        str(i): {"content": t, "lstrip": False, "normalized": False, "rstrip": False, "single_word": False, "special": True}
        for i, t in enumerate(specials)
    }
    config = {
        "tokenizer_class": "PreTrainedTokenizerFast",
        "bos_token": "<|begin_of_text|>",
        "eos_token": "<|end_of_text|>",
        "pad_token": "<|pad|>",
        "unk_token": None,
        "add_bos_token": False,
        "add_eos_token": False,
        "clean_up_tokenization_spaces": False,
        "model_max_length": model_max_length,
        "chat_template": CHAT_TEMPLATE,
        "added_tokens_decoder": added,
    }
    smap = {"bos_token": config["bos_token"], "eos_token": config["eos_token"], "pad_token": config["pad_token"],
            "additional_special_tokens": [t for t in specials if t not in (config["bos_token"], config["eos_token"], config["pad_token"])]}
    (out_dir / "tokenizer_config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out_dir / "special_tokens_map.json").write_text(json.dumps(smap, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
