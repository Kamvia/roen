# File: data_prep/fetch_hf.py
"""Fetch any Hugging Face dataset text field to JSONL, for use as a source in a mix file.

    python -I data_prep/fetch_hf.py --shard datasets/HuggingFaceTB/finemath/finemath-4plus/train-00000-of-00064.parquet \
        --column text --chars 40000000 --out data/math_train.jsonl
    python -I data_prep/fetch_hf.py --shard datasets/codeparrot/codeparrot-clean/file-000000000001.json.gz \
        --column content --chars 60000000 --out data/code_train.jsonl

--shard may be repeated; shards are read in order. Parquet, .jsonl, .jsonl.gz and .json.gz
(one JSON object per line) are supported. --skip-chars drops whole leading groups, so a
held-out file and a training file cut from the same shards with a larger skip never overlap.
Only openly downloadable shards work: gated datasets need the user's own token and licence.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hf_stream import stream_texts, write_jsonl  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--shard", action="append", required=True, help="hf path, e.g. datasets/ORG/NAME/file.parquet")
ap.add_argument("--column", default="text")
ap.add_argument("--skip-chars", type=int, default=0)
ap.add_argument("--chars", type=int, required=True)
ap.add_argument("--min-chars", type=int, default=1, help="drop documents shorter than this")
ap.add_argument("--out", type=Path, required=True)
args = ap.parse_args()
for s in args.shard:
    if not s.startswith("datasets/") or ".." in s.split("/"):
        sys.exit(f"error: --shard must look like datasets/ORG/NAME/path, got {s!r}")
args.out.parent.mkdir(parents=True, exist_ok=True)
total = write_jsonl(stream_texts(args.shard, args.column, args.skip_chars), args.out, args.chars, args.min_chars)
print("chars", total)
