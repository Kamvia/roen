# File: roen_tokenizer/train_spm.py
"""Train a SentencePiece tokenizer (Unigram by default) from a training-mix file, for
comparison with the roen pipeline.

    python -I roen_tokenizer/train_spm.py --mix mixes/ro.toml --vocab-size 32000 --out models/spm-unigram-32k

Settings follow how SentencePiece is configured for LLMs (Llama-style): full character
coverage, byte fallback, one digit per piece, no NFKC rewriting and no whitespace collapsing,
so text round-trips. Romanian NFC + cedilla mapping is applied to the training text, as in
the roen data pipeline; at encode time SentencePiece applies no normalization of its own.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import unicodedata
from pathlib import Path

import sentencepiece as spm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mix import interleave, load_mix, summary  # noqa: E402

CED = str.maketrans({"\u015f": "\u0219", "\u015e": "\u0218", "\u0163": "\u021b", "\u0162": "\u021a"})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mix", type=Path, required=True)
    ap.add_argument("--vocab-size", type=int, required=True)
    ap.add_argument("--model-type", choices=["unigram", "bpe"], default="unigram")
    ap.add_argument("--max-chars", type=int, default=None, help="override [mix] max_chars")
    ap.add_argument("--max-sentences", type=int, default=4_000_000, help="lines sampled by SentencePiece")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.vocab_size < 1000:
        sys.exit("error: --vocab-size must be at least 1000")

    mix = load_mix(args.mix, args.max_chars)
    args.out.mkdir(parents=True, exist_ok=True)
    text_path = args.out / "train.txt"
    lines = 0
    with text_path.open("w", encoding="utf-8") as f:
        for doc in interleave(mix):
            for line in unicodedata.normalize("NFC", doc).translate(CED).split("\n"):
                if line.strip():
                    f.write(line + "\n")
                    lines += 1

    spm.SentencePieceTrainer.train(
        input=str(text_path),
        model_prefix=str(args.out / "spm"),
        model_type=args.model_type,
        vocab_size=args.vocab_size,
        character_coverage=1.0,
        byte_fallback=True,
        split_digits=True,
        allow_whitespace_only_pieces=True,
        remove_extra_whitespaces=False,
        normalization_rule_name="identity",
        input_sentence_size=args.max_sentences,
        shuffle_input_sentence=True,
        max_sentence_length=1 << 16,
        num_threads=4,
        unk_id=0, bos_id=1, eos_id=2, pad_id=3,
        minloglevel=2,
    )
    text_path.unlink()
    (args.out / "spm.vocab").unlink(missing_ok=True)
    shutil.copyfile(args.mix, args.out / "mix.toml")
    sp = spm.SentencePieceProcessor(model_file=str(args.out / "spm.model"))
    manifest = {"vocab_size": sp.get_piece_size(), "model": f"sentencepiece-{args.model_type}",
                "normalizer": "none (training text NFC + cedilla mapped)", "lines": lines, **summary(mix)}
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in manifest.items() if k != "sources"}))


if __name__ == "__main__":
    main()
