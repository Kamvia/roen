# File: roen_tokenizer/train_spm.py
"""Train a SentencePiece Unigram tokenizer from a training-mix file and export it as tokenizer.json.

    python -I roen_tokenizer/train_spm.py --mix mixes/ro-en-80m.toml --vocab-size 96000 --out models/roen-spm-96k

Classic SentencePiece setup (character-level Unigram, character_coverage=1.0, byte fallback), on the
same document sample and layout snippets as train.py draws from the mix. Kept from roen:
NFC + comma-below -> cedilla inside the tokenizer, one digit per token, the 128 special tokens pinned to IDs
0..127. Whitespace is not collapsed and newlines are kept (as an internal marker), so every string
round-trips after normalization.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import unicodedata
from pathlib import Path

import sentencepiece as spm
from tokenizers import Tokenizer, decoders, models, normalizers

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build import COMMA_TO_CEDILLA, N_SPECIAL, special_tokens, write_hf_config  # noqa: E402
from mix import interleave, leftovers, load_mix, summary  # noqa: E402
from train import layout  # noqa: E402

SPACE = "\u2581"     # SentencePiece word-boundary marker
NEWLINE = "\u2424"   # stands in for "\n", since SentencePiece reads one sentence per line
MAX_LINE = 8192      # longer training lines are cut at a space near this length


COMMA_TABLE = str.maketrans(COMMA_TO_CEDILLA)


def normalize_ro(text: str) -> str:
    """The exported tokenizer's normalization (NFC + comma-below -> cedilla, twice), applied to the
    training text so pieces are learned in the same form the tokenizer will see."""
    for _ in range(2):
        text = unicodedata.normalize("NFC", text).translate(COMMA_TABLE)
    return text


def training_lines(text: str) -> list[str]:
    text = normalize_ro(text).replace("\r", "").replace("\n", NEWLINE)
    out: list[str] = []
    while len(text) > MAX_LINE:
        cut = text.rfind(" ", MAX_LINE // 2, MAX_LINE)
        cut = MAX_LINE if cut < 0 else cut
        out.append(text[:cut])
        text = text[cut:]
    if text:
        out.append(text)
    return out


def export(model_file: Path, out_dir: Path, vocab_size: int) -> Tokenizer:
    sp = spm.SentencePieceProcessor(model_file=str(model_file))
    pieces: list[tuple[str, float]] = [(t, 0.0) for t in special_tokens()]
    for i in range(sp.get_piece_size()):
        piece = sp.id_to_piece(i)
        if piece in ("<s>", "</s>"):
            continue
        pieces.append((piece, sp.get_score(i)))
    unk_id = next(i for i, (p, _) in enumerate(pieces) if p == "<unk>")
    tok = Tokenizer(models.Unigram(pieces, unk_id=unk_id, byte_fallback=True))
    ro = [normalizers.NFC()] + [normalizers.Replace(a, b) for a, b in COMMA_TO_CEDILLA.items()]
    tok.normalizer = normalizers.Sequence(
        ro * 2
        + [
            normalizers.Replace("\r\n", "\n"),
            normalizers.Replace("\n", NEWLINE),
            normalizers.Prepend(SPACE),
            normalizers.Replace(" ", SPACE),
        ]
    )
    tok.decoder = decoders.Sequence(
        [
            decoders.Replace(SPACE, " "),
            decoders.ByteFallback(),
            decoders.Fuse(),
            decoders.Replace(NEWLINE, "\n"),
            decoders.Strip(" ", 1, 0),
        ]
    )
    tok.add_special_tokens(special_tokens())
    if tok.get_vocab_size() != vocab_size:
        sys.exit(f"error: exported vocab {tok.get_vocab_size()} != {vocab_size}")
    for i, t in enumerate(special_tokens()):
        if tok.token_to_id(t) != i:
            sys.exit(f"error: special token {t} has ID {tok.token_to_id(t)}, expected {i}")
    tok.save(str(out_dir / "tokenizer.json"))
    return tok


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mix", type=Path, required=True, help="training-mix TOML file")
    ap.add_argument("--vocab-size", type=int, required=True, help="final size, special tokens included")
    ap.add_argument("--max-chars", type=int, default=None, help="override [mix] max_chars")
    ap.add_argument("--max-piece-length", type=int, default=16)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.vocab_size <= N_SPECIAL + 256 + 1000:
        sys.exit("error: --vocab-size too small for special tokens, byte fallback and pieces")
    if not args.mix.is_file():
        sys.exit(f"error: mix file not found: {args.mix}")
    mix = load_mix(args.mix, args.max_chars)

    args.out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        corpus = Path(tmp) / "corpus.txt"
        n_lines = 0
        with corpus.open("w", encoding="utf-8") as f:
            for doc in interleave(mix):
                for line in training_lines(doc):
                    f.write(line + "\n")
                    n_lines += 1
            stats: dict = {}
            for doc in layout(leftovers(mix), mix.layout_docs, stats):
                for line in training_lines(doc):
                    f.write(line + "\n")
                    n_lines += 1
        prefix = Path(tmp) / "spm"
        spm.SentencePieceTrainer.train(
            input=str(corpus),
            model_prefix=str(prefix),
            model_type="unigram",
            vocab_size=args.vocab_size - N_SPECIAL + 2,  # + <s>, </s> dropped at export; <unk> kept
            character_coverage=1.0,
            byte_fallback=True,
            split_digits=True,
            normalization_rule_name="identity",
            remove_extra_whitespaces=False,
            allow_whitespace_only_pieces=True,
            add_dummy_prefix=True,
            user_defined_symbols=[NEWLINE],
            max_sentence_length=MAX_LINE * 4,
            input_sentence_size=n_lines,
            shuffle_input_sentence=False,
            max_sentencepiece_length=args.max_piece_length,
            num_threads=args.threads,
            minloglevel=2,
        )
        export(prefix.with_suffix(".model"), args.out, args.vocab_size)

    write_hf_config(args.out)
    shutil.copyfile(args.mix, args.out / "mix.toml")
    manifest = {"vocab_size": args.vocab_size, "model": "sentencepiece-unigram", "pattern": "whitespace",
                "normalizer": "ro", "max_piece_length": args.max_piece_length, "special_tokens": N_SPECIAL,
                "training_lines": n_lines,
                "layout_docs": stats.get("layout_docs", 0), "layout_chars": stats.get("layout_chars", 0), **summary(mix)}
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in manifest.items() if k != "sources"}))


if __name__ == "__main__":
    main()
