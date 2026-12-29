# File: roen_tokenizer/build.py
"""Romanian + English byte-level BPE tokenizer.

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


def build_tokenizer(pattern: str = "o200k") -> Tokenizer:
    """An untrained tokenizer with the normalizer and pre-tokenizer described above."""
    tok = Tokenizer(models.BPE(byte_fallback=False))
    one_round = [normalizers.NFC()] + [normalizers.Replace(a, b) for a, b in CEDILLA_TO_COMMA.items()]
    tok.normalizer = normalizers.Sequence(one_round * 2)
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(PATTERNS[pattern]), behavior="isolated"),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    tok.decoder = decoders.ByteLevel()
    return tok
