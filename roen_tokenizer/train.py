# File: roen_tokenizer/train.py
"""Train one tokenizer from a training-mix file (see mix.py for the format).

    python -I roen_tokenizer/train.py --mix mixes/ro-en.toml --vocab-size 96000 --out models/roen-96k
    python -I roen_tokenizer/train.py --mix mixes/ro-en.toml --model unigram --vocab-size 96000 --out models/roen-uni-96k
    python -I roen_tokenizer/train.py --mix mixes/ro-en-80m.toml --entities entities/ro-en-80m.json \
        --vocab-size 64000 --out models/roen-ent-64k

Run from the repository root so the relative data paths in the mix files resolve.
Layout text is cut from documents left over after the main sample, so no document is
counted twice.
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
import shutil
import sys
from collections.abc import Iterator
from pathlib import Path

from tokenizers import pre_tokenizers, trainers

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build import MODELS, N_SPECIAL, NORMALIZERS, PATTERNS, build_tokenizer, special_tokens, write_hf_config  # noqa: E402
from clitics import Inventory, UnsafeInputError, preprocess  # noqa: E402
from mix import interleave, leftovers, load_mix, summary  # noqa: E402


def snippets(it: Iterator[str], rng: random.Random) -> Iterator[str]:
    for text in it:
        pos = 0
        while pos < len(text):
            size = rng.randint(200, 600)
            yield text[pos:pos + size]
            pos += size


def layout(sources: list[Iterator[str]], n_docs: int, stats: dict, seed: int = 0) -> Iterator[str]:
    """Layout text: snippets with spaces widened to runs of 2..32, tab runs,
    indented lines and blank-line runs, so whitespace runs become tokens. Web corpora
    collapse whitespace, so without this aligned tables cost one token per space.
    Snippets rotate across sources; when one runs out the others continue."""
    rng = random.Random(seed)
    streams = [snippets(it, rng) for it in sources]
    chars = made = 0
    while made < n_docs and streams:
        src = streams[made % len(streams)]
        text = next(src, None)
        if text is None:
            streams.remove(src)
            continue
        made += 1
        words = text.split(" ")
        out = [words[0]]
        for w in words[1:]:
            r = rng.random()
            if r < 0.20:
                sep = " " * rng.randint(2, 32)
            elif r < 0.24:
                sep = "\t" * rng.randint(1, 6)
            elif r < 0.30:
                sep = "\n" * rng.randint(1, 4) + " " * rng.choice((0, 2, 4, 8, 12, 16))
            else:
                sep = " "
            out.append(sep + w)
        doc = "".join(out)
        chars += len(doc)
        yield doc
    stats["layout_docs"] = made
    stats["layout_chars"] = chars


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mix", type=Path, required=True, help="training-mix TOML file")
    ap.add_argument("--vocab-size", type=int, required=True)
    ap.add_argument("--pattern", choices=sorted(PATTERNS), default="o200k")
    ap.add_argument("--normalizer", choices=NORMALIZERS, default="ro",
                    help="ro: NFC + comma-below -> cedilla (Romanian); nfc; none: byte-exact round-trip")
    ap.add_argument("--model", choices=MODELS, default="bpe", help="bpe: byte-level BPE; unigram: byte-level Unigram LM")
    ap.add_argument("--min-frequency", type=int, default=2, help="BPE only")
    ap.add_argument("--max-piece-length", type=int, default=24,
                    help="Unigram only: longest piece in byte-level characters (one per UTF-8 byte)")
    ap.add_argument("--max-chars", type=int, default=None, help="override [mix] max_chars")
    ap.add_argument("--entities", type=Path, default=None,
                    help="clitic entity inventory (build_entities.py); the corpus is preprocessed with it and its "
                         "units become atomic tokens after the 128 special tokens")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.vocab_size <= N_SPECIAL + 256:
        sys.exit(f"error: --vocab-size must exceed {N_SPECIAL + 256} (special tokens + byte alphabet)")
    if not args.mix.is_file():
        sys.exit(f"error: mix file not found: {args.mix}")
    mix = load_mix(args.mix, args.max_chars)
    inv = Inventory.load(args.entities) if args.entities else None
    specials = special_tokens() + (inv.special_tokens() if inv else [])
    if args.vocab_size <= len(specials) + 256:
        sys.exit(f"error: --vocab-size must exceed {len(specials) + 256} (special and entity tokens + byte alphabet)")

    if args.max_piece_length < 2:
        sys.exit("error: --max-piece-length must be at least 2")
    tok = build_tokenizer(args.pattern, args.normalizer, args.model)
    if args.model == "bpe":
        trainer = trainers.BpeTrainer(
            vocab_size=args.vocab_size,
            min_frequency=args.min_frequency,
            special_tokens=specials,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=False,
        )
    else:
        trainer = trainers.UnigramTrainer(
            vocab_size=args.vocab_size,
            special_tokens=specials,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            max_piece_length=args.max_piece_length,
            show_progress=False,
        )
    stats: dict = {}
    def layout_after_main() -> Iterator[str]:
        # leftovers() is read only once the main sample has been fully drawn
        yield from layout(leftovers(mix), mix.layout_docs, stats)

    corpus = itertools.chain(interleave(mix), layout_after_main())
    skipped = {"docs": 0}
    if inv is not None:
        def entity_corpus(docs: Iterator[str]) -> Iterator[str]:
            for d in docs:
                try:
                    yield preprocess(d, inv)
                except UnsafeInputError:
                    skipped["docs"] += 1
        corpus = entity_corpus(corpus)
    tok.train_from_iterator(corpus, trainer=trainer)
    for i, t in enumerate(specials):
        if tok.token_to_id(t) != i:
            sys.exit(f"error: special token {t!r} has ID {tok.token_to_id(t)}, expected {i}")

    args.out.mkdir(parents=True, exist_ok=True)
    tok.save(str(args.out / "tokenizer.json"))
    write_hf_config(args.out)
    shutil.copyfile(args.mix, args.out / "mix.toml")
    if inv is not None:
        inv.save(args.out / "entities.json")
    manifest = {"vocab_size": tok.get_vocab_size(), "model": args.model, "pattern": args.pattern,
                "normalizer": args.normalizer,
                **({"min_frequency": args.min_frequency} if args.model == "bpe" else {"max_piece_length": args.max_piece_length}),
                "special_tokens": N_SPECIAL,
                **({"entity_units": len(specials) - N_SPECIAL, "entity_skipped_docs": skipped["docs"]} if inv else {}),
                "layout_docs": stats.get("layout_docs", 0),
                "layout_chars": stats.get("layout_chars", 0), **summary(mix)}
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in manifest.items() if k != "sources"}))
    for s in manifest["sources"]:
        print(f"  {s['name']:12} target {s['target_share']:.3f} actual {s['actual_share']:.3f} chars {s['chars']}")


if __name__ == "__main__":
    main()
