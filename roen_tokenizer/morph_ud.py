# File: roen_tokenizer/morph_ud.py
"""Gold Romanian morphology test from the UD Romanian-RRT test split.

    python -I roen_tokenizer/morph_ud.py --ud UD_Romanian-RRT [--json OUT.json] name=path/tokenizer.json ...

Test items: lowercase noun, adjective and verb tokens of the test split whose stem | ending
split (ro_morph.stem_split, from form and lemma) uses an ending seen at least MIN_ENDING_FREQ
times in the train and dev splits. Lexicons used by tokenizers are built from train and dev
only, so the test split stays unseen.

Per tokenizer, weighted by occurrence:
- whole:    the word is a single token
- aligned:  among split words, there is a cut at the stem | ending boundary and none inside the stem
- bad cuts: share of all test words split without being aligned (lower is better)
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from loader import load  # noqa: E402
from morph_ro import PREFIX, boundaries  # noqa: E402
from ro_morph import lexicon, read_conllu, stem_split  # noqa: E402

MIN_ENDING_FREQ = 50


def test_items(ud: Path) -> Counter[tuple[str, str]]:
    endings, _ = lexicon([next(ud.glob("*-ud-train.conllu")), next(ud.glob("*-ud-dev.conllu"))])
    items: Counter[tuple[str, str]] = Counter()
    for form, lemma, upos in read_conllu(next(ud.glob("*-ud-test.conllu"))):
        split = stem_split(form, lemma, upos)
        if split and endings[split[1]] >= MIN_ENDING_FREQ:
            items[(form, split[0])] += 1
    return items


def score(tok, items: Counter[tuple[str, str]]) -> dict:
    total = whole = split = aligned = tokens = 0
    start = len(PREFIX)
    for (form, stem), n in items.items():
        cuts = boundaries(tok, PREFIX + form)
        inner = {b for b in cuts if start < b < start + len(form)}
        total += n
        tokens += n * (len(inner) + 1)
        if not inner:
            whole += n
            continue
        split += n
        edge = start + len(stem)
        if edge in inner and all(b >= edge for b in inner):
            aligned += n
    return {"whole": round(whole / total, 4), "aligned_of_split": round(aligned / split, 4) if split else None,
            "bad_cuts": round((split - aligned) / total, 4), "tokens_per_word": round(tokens / total, 4)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ud", type=Path, required=True, help="UD_Romanian-RRT directory")
    ap.add_argument("--json", type=Path, default=None)
    ap.add_argument("tokenizers", nargs="+", help="name=path/tokenizer.json or name=path/spm.model")
    args = ap.parse_args()
    items = test_items(args.ud)
    print(f"gold test items: {len(items)} types, {sum(items.values())} occurrences; examples: "
          + ", ".join(f"{s}|{f[len(s):]}" for (f, s), _ in items.most_common(10)) + "\n")
    rows = []
    for spec in args.tokenizers:
        name, path = spec.split("=", 1)
        tok = load(path)
        rows.append({"name": name, "vocab": tok.get_vocab_size(), **score(tok, items)})
    rows.sort(key=lambda r: r["bad_cuts"])
    print(f"{'tokenizer':26}{'vocab':>8}{'whole':>8}{'aligned':>9}{'bad cuts':>10}{'tok/word':>10}")
    for r in rows:
        al = "" if r["aligned_of_split"] is None else f"{r['aligned_of_split']:.1%}"
        print(f"{r['name']:26}{r['vocab']:>8}{r['whole']:>8.1%}{al:>9}{r['bad_cuts']:>10.1%}{r['tokens_per_word']:>10.3f}")
    print("\nwhole: kept as one token; aligned: split words cut at stem|ending and not inside the stem;"
          " bad cuts: test words split but not aligned; tok/word: tokens per test word (occurrence-weighted)")
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps({"items": len(items), "occurrences": sum(items.values()),
                                         "min_ending_freq": MIN_ENDING_FREQ, "rows": rows},
                                        indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
