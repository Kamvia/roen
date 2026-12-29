# File: data_prep/hf_stream.py
"""Stream the text column of one Hugging Face parquet shard to JSONL, row group by row group,
with retries on rate limits and transient network errors."""

from __future__ import annotations

import json
import time
from collections.abc import Iterator
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

RETRIES = 6


def _with_retry(fn, what: str):
    for attempt in range(RETRIES):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 - network and HTTP errors vary by backend
            if attempt == RETRIES - 1:
                raise
            wait = min(60, 5 * 2 ** attempt)
            print(f"retry {attempt + 1}/{RETRIES - 1} for {what} in {wait}s ({type(exc).__name__})", flush=True)
            time.sleep(wait)
    raise RuntimeError("unreachable")


def stream_texts(path: str, skip_chars: int = 0) -> Iterator[str]:
    """Yield texts, dropping whole leading row groups until skip_chars characters were passed."""
    fs = HfFileSystem()
    f = _with_retry(lambda: fs.open(path, "rb", block_size=16 * 1024 * 1024), path)
    with f:
        pf = _with_retry(lambda: pq.ParquetFile(f), path)
        seen = 0
        for rg in range(pf.num_row_groups):
            texts = _with_retry(lambda: pf.read_row_group(rg, columns=["text"]), f"{path} rg {rg}").column("text").to_pylist()
            if seen < skip_chars:
                seen += sum(len(t) for t in texts)
                continue
            yield from texts


def write_jsonl(texts: Iterator[str], out: Path, target_chars: int) -> int:
    total = 0
    with out.open("w", encoding="utf-8") as fo:
        for t in texts:
            fo.write(json.dumps({"text": t}, ensure_ascii=False) + "\n")
            total += len(t)
            if total >= target_chars:
                break
    return total
