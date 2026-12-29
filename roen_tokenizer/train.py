# File: roen_tokenizer/train.py
"""Train one Romanian + English candidate.

    python -I roen_tokenizer/train.py --ro RO.txt --en EN.txt --ro-share 0.7 \
        --max-chars 560000000 --vocab-size 96000 --pattern o200k --out models/roen-96k-o200k

Input files hold one document per line with newlines escaped as a literal backslash-n.
Documents are interleaved so the running Romanian share stays at --ro-share.
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
import sys
from collections.abc import Iterator
from pathlib import Path

from tokenizers import pre_tokenizers, trainers

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build import N_SPECIAL, build_tokenizer, special_tokens  # noqa: E402


def docs(path: Path) -> Iterator[str]:
    with path.open(encoding="utf-8") as f:
        for line in f:
            text = line.rstrip("\n").replace("\\n", "\n")
            if text:
                yield text


def mixed(ro: Path, en: Path, share: float, budget: int, stats: dict) -> Iterator[str]:
    ro_it, en_it = docs(ro), docs(en)
    ro_c = en_c = 0
    while ro_c + en_c < budget:
        want_ro = ro_c <= share * (ro_c + en_c)
        it = ro_it if want_ro else en_it
        text = next(it, None)
        if text is None:
            break
        if want_ro:
            ro_c += len(text)
        else:
            en_c += len(text)
        yield text
    stats.update(ro_chars=ro_c, en_chars=en_c)


def layout(ro: Path, en: Path, n_docs: int, stats: dict, seed: int = 0) -> Iterator[str]:
    """Layout text: real snippets with spaces widened to runs of 2..32,
    tab runs, indented lines and blank-line runs, so whitespace runs become tokens.
    Web corpora collapse whitespace, so without this aligned tables cost one token per space."""
    rng = random.Random(seed)
    sources = [docs(ro), docs(en)]
    chars = 0
    for i in range(n_docs):
        text = next(sources[i % 2], None)
        if text is None:
            break
        words = text[: rng.randint(200, 600)].split(" ")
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
    stats["layout_docs"] = n_docs
    stats["layout_chars"] = chars


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ro", type=Path, required=True)
    ap.add_argument("--en", type=Path, required=True)
    ap.add_argument("--ro-share", type=float, default=0.7)
    ap.add_argument("--max-chars", type=int, default=560_000_000)
    ap.add_argument("--vocab-size", type=int, required=True)
    ap.add_argument("--pattern", choices=["rai", "o200k"], default="o200k")
    ap.add_argument("--min-frequency", type=int, default=2)
    ap.add_argument("--layout-docs", type=int, default=20000)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if not 0 < args.ro_share < 1:
        sys.exit("error: --ro-share must be in (0, 1)")

    tok = build_tokenizer(args.pattern)
    trainer = trainers.BpeTrainer(
        vocab_size=args.vocab_size,
        min_frequency=args.min_frequency,
        special_tokens=special_tokens(),
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    stats: dict = {}
    corpus = itertools.chain(mixed(args.ro, args.en, args.ro_share, args.max_chars, stats),
                             layout(args.ro, args.en, args.layout_docs, stats))
    tok.train_from_iterator(corpus, trainer=trainer)
    for i, t in enumerate(special_tokens()):
        if tok.token_to_id(t) != i:
            sys.exit(f"error: special token {t} has ID {tok.token_to_id(t)}, expected {i}")

    args.out.mkdir(parents=True, exist_ok=True)
    tok.save(str(args.out / "tokenizer.json"))
    manifest = {"vocab_size": tok.get_vocab_size(), "pattern": args.pattern, "ro_share": args.ro_share,
                "min_frequency": args.min_frequency, "special_tokens": N_SPECIAL, **stats}
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest))


if __name__ == "__main__":
    main()
