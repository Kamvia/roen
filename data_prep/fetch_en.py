# File: data_prep/fetch_en.py
"""Fetch English educational text (FineWeb-Edu sample-10BT) to JSONL.

Held-out (first row groups):   python -I data_prep/fetch_en.py --chars 10000000 --out data/en_heldout.jsonl
Training (later row groups):   python -I data_prep/fetch_en.py --skip-chars 61000000 --chars 190000000 --out data/en_train.jsonl

--skip-chars drops whole leading row groups, so any value above the held-out size keeps the two disjoint.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hf_stream import stream_texts, write_jsonl  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--shard", default="datasets/HuggingFaceFW/fineweb-edu/sample/10BT/000_00000.parquet")
ap.add_argument("--skip-chars", type=int, default=0)
ap.add_argument("--chars", type=int, required=True)
ap.add_argument("--out", type=Path, required=True)
args = ap.parse_args()
args.out.parent.mkdir(parents=True, exist_ok=True)
print("en chars", write_jsonl(stream_texts([args.shard], skip_chars=args.skip_chars), args.out, args.chars))
