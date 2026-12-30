# File: roen_tokenizer/morph_ro.py
"""Romanian morphological alignment: do token boundaries fall where inflectional suffixes start?

    python -I roen_tokenizer/morph_ro.py --rai RAI_REPO [--json OUT.json] name=path/tokenizer.json name=path/spm.model ...

Test words come from rai's curated held-out set (wiki, legal, books). A word counts when it
is stem + suffix for a suffix in SUFFIXES, the stem (3+ letters) also occurs as a standalone
word, and both occur at least MIN_FREQ times; the longest such suffix wins (drum|urilor,
cas|elor, drum|ul). This is a heuristic proxy for morphological quality, not a gold standard.

Per tokenizer, weighted by word frequency:
- whole:   the word is a single token
- aligned: among words split into 2+ tokens, every cut falls on a morpheme boundary
           (drum|urilor and drumuri|lor are aligned, dru|murilor is not)
- bad cuts: share of all test words cut inside a morpheme (lower is better)
- tokens:  average tokens per test word
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from loader import SentencePieceAdapter, load  # noqa: E402

# Unambiguous noun endings only; short endings such as -a, -ea, -ii match too many unrelated words.
SUFFIXES = ["urilor", "ului", "ilor", "elor", "uri", "lor", "ul", "le"]
# Suffixes made of two morphemes (plural + definite article); a cut between them is correct too.
SUFFIX_PARTS = {"urilor": ["uri", "lor"], "ilor": ["i", "lor"], "elor": ["e", "lor"]}
DOMAINS = ["wiki", "legal", "books"]
MIN_FREQ = 5
MIN_STEM = 3
WORD = re.compile(r"[^\W\d_]+", re.UNICODE)
PREFIX = "a "


def test_words(rai: Path) -> list[tuple[str, str, int]]:
    counts: Counter[str] = Counter()
    for d in DOMAINS:
        for line in (rai / "eval" / "tokenizer" / f"{d}.jsonl").open(encoding="utf-8"):
            counts.update(w for w in WORD.findall(json.loads(line)["text"]) if w.islower())
    out = []
    for word, n in counts.items():
        if n < MIN_FREQ:
            continue
        for suf in sorted(SUFFIXES, key=len, reverse=True):
            stem = word[: -len(suf)]
            if word.endswith(suf) and len(stem) >= MIN_STEM and counts.get(stem, 0) >= MIN_FREQ:
                out.append((word, stem, n))
                break
    return out


def boundaries(tok, text: str) -> set[int]:
    """Character positions in text where one token ends and the next begins."""
    if isinstance(tok, SentencePieceAdapter):
        pieces = tok.pieces(text)
        lengths = [len(p) for p in pieces]
        shift = sum(lengths) - len(text)  # dummy prefix adds one leading space
        cut, pos = set(), -shift
        for n in lengths:
            pos += n
            cut.add(pos)
        return cut
    enc = tok.encode(text, add_special_tokens=False)
    return {end for _, end in enc.offsets}


def score(tok, words: list[tuple[str, str, int]]) -> dict:
    total = whole = split = aligned = tokens = 0
    start = len(PREFIX)
    for word, stem, n in words:
        cuts = boundaries(tok, PREFIX + word)
        inner = {b for b in cuts if start < b < start + len(word)}
        total += n
        tokens += n * (len(inner) + 1)
        if not inner:
            whole += n
            continue
        split += n
        morph, pos = set(), start + len(stem)
        morph.add(pos)
        for part in SUFFIX_PARTS.get(word[len(stem):], [])[:-1]:
            pos += len(part)
            morph.add(pos)
        if inner <= morph:
            aligned += n
    return {"whole": round(whole / total, 4), "aligned_of_split": round(aligned / split, 4) if split else None,
            "bad_cuts": round((split - aligned) / total, 4), "tokens_per_word": round(tokens / total, 4)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rai", type=Path, required=True)
    ap.add_argument("--json", type=Path, default=None)
    ap.add_argument("tokenizers", nargs="+", help="name=path/tokenizer.json or name=path/spm.model")
    args = ap.parse_args()
    words = test_words(args.rai)
    print(f"test words: {len(words)} types, {sum(n for *_, n in words)} occurrences; "
          f"examples: {', '.join(f'{s}|{w[len(s):]}' for w, s, _ in sorted(words, key=lambda x: -x[2])[:8])}\n")
    rows = []
    for spec in args.tokenizers:
        name, path = spec.split("=", 1)
        tok = load(path)
        rows.append({"name": name, "vocab": tok.get_vocab_size(), **score(tok, words)})
    rows.sort(key=lambda r: r["bad_cuts"])
    print(f"{'tokenizer':26}{'vocab':>8}{'whole':>8}{'aligned':>9}{'bad cuts':>10}{'tok/word':>10}")
    for r in rows:
        print(f"{r['name']:26}{r['vocab']:>8}{r['whole']:>8.1%}{r['aligned_of_split']:>9.1%}{r['bad_cuts']:>10.1%}{r['tokens_per_word']:>10.3f}")
    print("\nwhole: test words kept as one token; aligned: split words whose every cut is on a morpheme boundary;"
          " bad cuts: test words cut inside a morpheme; tok/word: tokens per test word (all frequency-weighted)")
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps({"suffixes": SUFFIXES, "test_word_types": len(words),
                                         "test_word_occurrences": sum(n for *_, n in words), "rows": rows},
                                        indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
