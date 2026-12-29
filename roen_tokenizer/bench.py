# File: roen_tokenizer/bench.py
"""Benchmark tokenizer.json files on rai's curated Romanian held-out set and on a
disjoint English held-out sample; rai candidates come from its gate report.

    python -I roen_tokenizer/bench.py [--json OUT.json] RAI_REPO data/en_heldout.jsonl name=path/tokenizer.json ...
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from tokenizers import Tokenizer

ARGS = sys.argv[1:]
JSON_OUT = None
if ARGS[:1] == ["--json"]:
    JSON_OUT, ARGS = Path(ARGS[1]), ARGS[2:]
RAI, EN = Path(ARGS[0]), Path(ARGS[1])
SPECS = dict(a.split("=", 1) for a in ARGS[2:])
WORD = re.compile(r"\w+", re.UNICODE)
DOMAINS = ["wiki", "books", "legal"]
EN_CHARS = 10_000_000
PROBES = ["ȘTEFAN CEL MARE", "s-a dus într-o zi să-și ia", "Şi ţara", "responsabilitatea", "getUserName(id)"]

ro = {d: [json.loads(l)["text"] for l in (RAI / "eval" / "tokenizer" / f"{d}.jsonl").open(encoding="utf-8")] for d in DOMAINS}
ro_words = sum(len(WORD.findall(t)) for d in DOMAINS for t in ro[d])
en: list[str] = []
en_chars = 0
for line in EN.open(encoding="utf-8"):
    t = json.loads(line)["text"]
    en.append(t)
    en_chars += len(t)
    if en_chars >= EN_CHARS:
        break
en_words = sum(len(WORD.findall(t)) for t in en)


def lossless(tok: Tokenizer, texts: list[str]) -> int:
    fails = 0
    for t, e in zip(texts, tok.encode_batch(texts, add_special_tokens=False)):
        if tok.decode(e.ids, skip_special_tokens=False) != t:
            fails += 1
    return fails


rows = []
for name, path in SPECS.items():
    tok = Tokenizer.from_file(path)
    per = {d: sum(len(e.ids) for e in tok.encode_batch(ro[d], add_special_tokens=False)) for d in DOMAINS}
    en_tok = sum(len(e.ids) for e in tok.encode_batch(en, add_special_tokens=False))
    sample = [t for d in DOMAINS for t in ro[d][:100]]
    probes = [len(tok.encode(p, add_special_tokens=False).ids) for p in PROBES]
    rows.append((name, tok.get_vocab_size(), sum(per.values()) / ro_words, per, en_tok / en_words, lossless(tok, sample), probes))

gate = json.loads((RAI / "reports" / "tokenizer" / "gate.json").read_text())["tokenizers"]
for size in (64, 96, 128):
    per = {d: gate[f"artifacts/tokenizers/bpe-{size}k-ro70"]["domains"][d]["tokens"] for d in DOMAINS}
    rows.append((f"rai {size}k-ro70 *", size * 1000, sum(per.values()) / ro_words, per, None, None, None))

rows.sort(key=lambda r: r[2])
print(f"{'tokenizer':26}{'vocab':>8}{'ro tpw':>8}{'wiki':>7}{'books':>7}{'legal':>7}{'en tpw':>8}{'lossy':>6}  probes " + " | ".join(PROBES))
for name, vocab, tpw, per, en_tpw, fails, probes in rows:
    cpt = [sum(len(t) for t in ro[d]) / per[d] for d in DOMAINS]
    print(f"{name:26}{vocab:>8}{tpw:>8.3f}" + "".join(f"{c:>7.2f}" for c in cpt)
          + f"{'' if en_tpw is None else f'{en_tpw:.3f}':>8}{'' if fails is None else fails:>6}  {'' if probes is None else probes}")
print("\nro tpw: tokens per word on rai curated (wiki+books+legal); wiki/books/legal: chars per token;"
      " en tpw: tokens per word on English held-out; lossy: decode mismatches in 300 docs; * rai gate counts")

if JSON_OUT is not None:
    JSON_OUT.write_text(json.dumps({
        "ro_words": ro_words, "en_words": en_words, "en_chars": en_chars, "probes": PROBES,
        "rows": [{"name": r[0], "vocab": r[1], "ro_tokens_per_word": round(r[2], 4), "ro_tokens": r[3],
                  "ro_chars_per_token": {d: round(sum(len(t) for t in ro[d]) / r[3][d], 3) for d in DOMAINS},
                  "en_tokens_per_word": None if r[4] is None else round(r[4], 4),
                  "lossy_docs_of_300": r[5], "probe_tokens": r[6]} for r in rows],
    }, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
