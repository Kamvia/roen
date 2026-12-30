# File: roen_tokenizer/bench.py
"""Benchmark tokenizer.json files on rai's curated Romanian held-out set, a disjoint English
held-out sample, and any extra held-out sets (code, maths, ...). rai candidates come from its
gate report.

    python -I roen_tokenizer/bench.py --rai RAI_REPO --en data/en_heldout.jsonl \
        [--extra code=data/code_heldout.jsonl --extra math=data/math_heldout.jsonl] \
        [--json reports/bench.json] name=path/tokenizer.json ...
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from loader import load  # noqa: E402

WORD = re.compile(r"\w+", re.UNICODE)
DOMAINS = ["wiki", "books", "legal"]
HELDOUT_CHARS = 10_000_000
PROBES = ["ȘTEFAN CEL MARE", "s-a dus într-o zi să-și ia", "Şi ţara", "responsabilitatea", "getUserName(id)"]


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


def pair(value: str) -> tuple[str, str]:
    if "=" not in value:
        raise argparse.ArgumentTypeError(f"expected name=path, got {value!r}")
    name, path = value.split("=", 1)
    if not Path(path).is_file():
        raise argparse.ArgumentTypeError(f"file not found: {path}")
    return name, path


def count(tok, texts: list[str]) -> int:
    return sum(len(e.ids) for e in tok.encode_batch(texts, add_special_tokens=False))


def lossless_failures(tok, texts: list[str]) -> int:
    encs = tok.encode_batch(texts, add_special_tokens=False)
    return sum(tok.decode(e.ids, skip_special_tokens=False) != t for t, e in zip(texts, encs))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rai", type=Path, required=True, help="rai repository (eval/tokenizer, reports/tokenizer)")
    ap.add_argument("--en", type=Path, required=True, help="English held-out JSONL")
    ap.add_argument("--extra", type=pair, action="append", default=[], help="name=held-out.jsonl, chars/token reported")
    ap.add_argument("--json", type=Path, default=None)
    ap.add_argument("tokenizers", type=pair, nargs="+", help="name=path/tokenizer.json or name=path/spm.model")
    args = ap.parse_args()

    ro = {d: read_jsonl(args.rai / "eval" / "tokenizer" / f"{d}.jsonl", 1 << 62) for d in DOMAINS}
    ro_words = sum(len(WORD.findall(t)) for d in DOMAINS for t in ro[d])
    ro_chars = {d: sum(len(t) for t in ro[d]) for d in DOMAINS}
    en = read_jsonl(args.en, HELDOUT_CHARS)
    en_words = sum(len(WORD.findall(t)) for t in en)
    extra = {name: read_jsonl(Path(p), HELDOUT_CHARS) for name, p in args.extra}
    extra_chars = {k: sum(len(t) for t in v) for k, v in extra.items()}
    check_docs = [t for d in DOMAINS for t in ro[d][:100]] + en[:100] + [t for v in extra.values() for t in v[:50]]

    rows = []
    for name, path in args.tokenizers:
        tok = load(path)
        per = {d: count(tok, ro[d]) for d in DOMAINS}
        rows.append({
            "name": name, "vocab": tok.get_vocab_size(),
            "ro_tokens_per_word": round(sum(per.values()) / ro_words, 4), "ro_tokens": per,
            "ro_chars_per_token": {d: round(ro_chars[d] / per[d], 3) for d in DOMAINS},
            "en_tokens_per_word": round(count(tok, en) / en_words, 4),
            "extra_chars_per_token": {k: round(extra_chars[k] / count(tok, v), 3) for k, v in extra.items()},
            "lossy_docs": lossless_failures(tok, check_docs), "checked_docs": len(check_docs),
            "probe_tokens": [len(tok.encode(p, add_special_tokens=False).ids) for p in PROBES],
        })

    gate = json.loads((args.rai / "reports" / "tokenizer" / "gate.json").read_text())["tokenizers"]
    for size in (64, 96, 128):
        per = {d: gate[f"artifacts/tokenizers/bpe-{size}k-ro70"]["domains"][d]["tokens"] for d in DOMAINS}
        rows.append({"name": f"rai {size}k-ro70 *", "vocab": size * 1000,
                     "ro_tokens_per_word": round(sum(per.values()) / ro_words, 4), "ro_tokens": per,
                     "ro_chars_per_token": {d: round(ro_chars[d] / per[d], 3) for d in DOMAINS},
                     "en_tokens_per_word": None, "extra_chars_per_token": {}, "lossy_docs": None,
                     "checked_docs": None, "probe_tokens": None})
    rows.sort(key=lambda r: r["ro_tokens_per_word"])

    names = list(extra)
    print(f"{'tokenizer':26}{'vocab':>8}{'ro tpw':>8}{'wiki':>7}{'books':>7}{'legal':>7}{'en tpw':>8}"
          + "".join(f"{n:>7}" for n in names) + f"{'lossy':>7}  probes " + " | ".join(PROBES))
    for r in rows:
        cpt = r["ro_chars_per_token"]
        en_cell = "" if r["en_tokens_per_word"] is None else f"{r['en_tokens_per_word']:.3f}"
        ex = "".join(f"{r['extra_chars_per_token'].get(n, ''):>7}" for n in names)
        lossy = "" if r["lossy_docs"] is None else str(r["lossy_docs"])
        print(f"{r['name']:26}{r['vocab']:>8}{r['ro_tokens_per_word']:>8.3f}" + "".join(f"{cpt[d]:>7.2f}" for d in DOMAINS)
              + f"{en_cell:>8}{ex}{lossy:>7}  {'' if r['probe_tokens'] is None else r['probe_tokens']}")
    print("\nro tpw: tokens per word on rai curated (wiki+books+legal); wiki/books/legal and extra sets: chars per token;"
          " en tpw: tokens per word on English held-out; lossy: decode mismatches; * rai gate counts")

    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps({
            "ro_words": ro_words, "en_words": en_words, "en_chars": sum(len(t) for t in en),
            "extra_chars": extra_chars, "probes": PROBES, "rows": rows,
        }, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
