# File: data_prep/prep_ro.py
"""Normalize Romanian text (NFC, comma-below -> cedilla) and drop every document that
shares a 13-word shingle with rai's public curated held-out set (wiki, legal, books).

    python -I data_prep/prep_ro.py --rai RAI_REPO --src data/fw2_ro.jsonl --out data/ro_train.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from pathlib import Path

N = 13
WORD = re.compile(r"\w+", re.UNICODE)
CED = str.maketrans({"\u0219": "\u015f", "\u0218": "\u015e", "\u021b": "\u0163", "\u021a": "\u0162"})


def norm(t: str) -> str:
    return unicodedata.normalize("NFC", t).translate(CED)


def shingles(t: str) -> set[str]:
    w = WORD.findall(t.lower())
    return {" ".join(w[i:i + N]) for i in range(len(w) - N + 1)}


ap = argparse.ArgumentParser()
ap.add_argument("--rai", type=Path, required=True)
ap.add_argument("--src", type=Path, required=True)
ap.add_argument("--out", type=Path, required=True)
args = ap.parse_args()

held: set[str] = set()
for d in ("wiki", "legal", "books"):
    for line in (args.rai / "eval" / "tokenizer" / f"{d}.jsonl").open(encoding="utf-8"):
        held |= shingles(norm(json.loads(line)["text"]))
print("held-out shingles", len(held), flush=True)

kept = dropped = chars = 0
with args.src.open(encoding="utf-8") as fi, args.out.open("w", encoding="utf-8") as fo:
    for line in fi:
        t = norm(json.loads(line)["text"])
        if not t or not held.isdisjoint(shingles(t)):
            dropped += 1
            continue
        fo.write(json.dumps({"text": t}, ensure_ascii=False) + "\n")
        kept += 1
        chars += len(t)
print(f"kept {kept} dropped {dropped} chars {chars}")
