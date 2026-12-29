# File: data_prep/fetch_ro.py
"""Fetch Romanian web text (FineWeb-2 ron_Latn) to JSONL.

    python -I data_prep/fetch_ro.py --chars 400000000 --out data/fw2_ro.jsonl
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hf_stream import stream_texts, write_jsonl  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--shard", default="datasets/HuggingFaceFW/fineweb-2/data/ron_Latn/train/000_00001.parquet")
ap.add_argument("--chars", type=int, default=400_000_000)
ap.add_argument("--out", type=Path, required=True)
args = ap.parse_args()
args.out.parent.mkdir(parents=True, exist_ok=True)
print("ro chars", write_jsonl(stream_texts([args.shard]), args.out, args.chars))
