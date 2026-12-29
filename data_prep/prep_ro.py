# File: data_prep/prep_ro.py
"""Normalize FineWeb-2 Romanian text (NFC, cedilla -> comma-below) and drop any
document sharing a 13-word shingle with rai's public curated held-out set."""
import json
import re
import sys
import unicodedata
from pathlib import Path

RAI = Path(sys.argv[1])
SRC = Path(sys.argv[2])
DST = Path(sys.argv[3])
N = 13
WORD = re.compile(r"\w+", re.UNICODE)
CED = str.maketrans({"ş": "ș", "Ş": "Ș", "ţ": "ț", "Ţ": "Ț"})


def norm(t: str) -> str:
    return unicodedata.normalize("NFC", t).translate(CED)


def shingles(t: str):
    w = WORD.findall(t.lower())
    return {hash(" ".join(w[i:i + N])) for i in range(len(w) - N + 1)}


held = set()
for d in ("wiki", "legal", "books"):
    for line in (RAI / "eval" / "tokenizer" / f"{d}.jsonl").open(encoding="utf-8"):
        held |= shingles(json.loads(line)["text"])
print("held-out shingles", len(held), flush=True)

kept = dropped = chars = 0
with SRC.open(encoding="utf-8") as fi, DST.open("w", encoding="utf-8") as fo:
    for line in fi:
        t = norm(json.loads(line)["text"])
        if held & shingles(t):
            dropped += 1
            continue
        fo.write(t.replace("\n", "\\n") + "\n")
        kept += 1
        chars += len(t)
print(f"kept {kept} dropped {dropped} chars {chars}")
