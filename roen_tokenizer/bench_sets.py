# File: roen_tokenizer/bench_sets.py
"""Benchmark tokenizer.json files on any number of held-out JSONL sets.

    python -I roen_tokenizer/bench_sets.py --set wiki=data/wiki_en_heldout.jsonl --set code=data/code_heldout.jsonl \
        [--prose wiki --prose books] [--json reports/bench_en.json] name=path/tokenizer.json ...

Per set: characters per token (higher is better). Prose sets (--prose, default: every set)
also give tokens per word. Overall: total characters / total tokens across all sets, and the
geometric mean of per-set characters per token, so no single large set dominates.
Every tokenizer must round-trip the checked documents exactly.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from loader import load  # noqa: E402

WORD = re.compile(r"\w+", re.UNICODE)
SET_CHARS = 10_000_000
CHECK_DOCS = 50


def pair(value: str) -> tuple[str, str]:
    if "=" not in value:
        raise argparse.ArgumentTypeError(f"expected name=path, got {value!r}")
    name, path = value.split("=", 1)
    if not Path(path).is_file():
        raise argparse.ArgumentTypeError(f"file not found: {path}")
    return name, path


def read_jsonl(path: Path, limit: int) -> list[str]:
    out, n = [], 0
    with path.open(encoding="utf-8") as f:
        for line in f:
            t = json.loads(line)["text"]
            out.append(t)
            n += len(t)
            if n >= limit:
                break
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", dest="sets", type=pair, action="append", required=True, help="name=held-out.jsonl")
    ap.add_argument("--prose", action="append", default=None, help="sets that also report tokens per word")
    ap.add_argument("--json", type=Path, default=None)
    ap.add_argument("tokenizers", type=pair, nargs="+", help="name=path/tokenizer.json or name=path/spm.model")
    args = ap.parse_args()

    sets = {name: read_jsonl(Path(p), SET_CHARS) for name, p in args.sets}
    chars = {k: sum(len(t) for t in v) for k, v in sets.items()}
    words = {k: sum(len(WORD.findall(t)) for t in v) for k, v in sets.items()}
    prose = args.prose if args.prose is not None else list(sets)
    unknown = set(prose) - set(sets)
    if unknown:
        raise SystemExit(f"error: --prose names unknown sets {sorted(unknown)}")

    rows = []
    for name, path in args.tokenizers:
        tok = load(path)
        tokens, lossy = {}, 0
        for k, texts in sets.items():
            encs = tok.encode_batch(texts, add_special_tokens=False)
            tokens[k] = sum(len(e.ids) for e in encs)
            lossy += sum(tok.decode(e.ids, skip_special_tokens=False) != t for t, e in zip(texts[:CHECK_DOCS], encs[:CHECK_DOCS]))
        cpt = {k: chars[k] / tokens[k] for k in sets}
        rows.append({
            "name": name, "vocab": tok.get_vocab_size(), "tokens": tokens,
            "chars_per_token": {k: round(v, 3) for k, v in cpt.items()},
            "tokens_per_word": {k: round(tokens[k] / words[k], 4) for k in prose},
            "overall_chars_per_token": round(sum(chars.values()) / sum(tokens.values()), 3),
            "geomean_chars_per_token": round(math.exp(sum(math.log(v) for v in cpt.values()) / len(cpt)), 3),
            "lossy_docs": lossy, "checked_docs": CHECK_DOCS * len(sets),
        })
    rows.sort(key=lambda r: -r["geomean_chars_per_token"])

    names = list(sets)
    print(f"{'tokenizer':24}{'vocab':>8}" + "".join(f"{n:>9}" for n in names) + f"{'geomean':>9}{'overall':>9}{'lossy':>7}")
    for r in rows:
        print(f"{r['name']:24}{r['vocab']:>8}" + "".join(f"{r['chars_per_token'][n]:>9.3f}" for n in names)
              + f"{r['geomean_chars_per_token']:>9.3f}{r['overall_chars_per_token']:>9.3f}{r['lossy_docs']:>7}")
    print("\ncolumns: characters per token on each held-out set (higher is better); geomean: geometric mean over sets;"
          " overall: all characters / all tokens; lossy: decode mismatches")
    if prose:
        print(f"\n{'tokens per word':24}" + "".join(f"{n:>9}" for n in prose))
        for r in rows:
            print(f"{r['name']:24}" + "".join(f"{r['tokens_per_word'][n]:>9.3f}" for n in prose))

    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps({"sets": {k: {"chars": chars[k], "words": words[k], "docs": len(sets[k])} for k in sets},
                                         "prose_sets": prose, "rows": rows}, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
