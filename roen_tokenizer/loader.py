# File: roen_tokenizer/loader.py
"""Load a tokenizer for benchmarking: a Hugging Face tokenizer.json, or a SentencePiece
.model file wrapped to the same minimal interface (encode, encode_batch, decode,
get_vocab_size)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from tokenizers import Tokenizer


@dataclass
class _Encoding:
    ids: list[int]


class SentencePieceAdapter:
    def __init__(self, path: str) -> None:
        import sentencepiece as spm

        self._sp = spm.SentencePieceProcessor(model_file=path)

    def encode(self, text: str, add_special_tokens: bool = False) -> _Encoding:
        return _Encoding(self._sp.encode(text))

    def encode_batch(self, texts: list[str], add_special_tokens: bool = False) -> list[_Encoding]:
        return [_Encoding(ids) for ids in self._sp.encode(texts)]

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        return self._sp.decode(ids)

    def get_vocab_size(self) -> int:
        return self._sp.get_piece_size()

    def pieces(self, text: str) -> list[str]:
        return [p.replace("\u2581", " ") for p in self._sp.encode(text, out_type=str)]


def load(path: str):
    """Tokenizer.from_file for .json, SentencePieceAdapter for .model."""
    if Path(path).suffix == ".model":
        return SentencePieceAdapter(path)
    return Tokenizer.from_file(path)


def pieces(tok, text: str) -> list[str]:
    """Surface strings of the tokens of text, in order (byte-level tokens decoded)."""
    if isinstance(tok, SentencePieceAdapter):
        return tok.pieces(text)
    enc = tok.encode(text, add_special_tokens=False)
    return [text[start:end] for start, end in enc.offsets]
