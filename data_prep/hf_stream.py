# File: data_prep/hf_stream.py
"""Stream one text field from Hugging Face dataset shards (parquet, .jsonl, .jsonl.gz,
.json.gz) to JSONL, with retries on rate limits and transient network errors."""

from __future__ import annotations

import gzip
import io
import json
import time
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import TypeVar

import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

RETRIES = 6
T = TypeVar("T")


def _with_retry(fn: Callable[[], T], what: str) -> T:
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


def _parquet_groups(fs: HfFileSystem, path: str, column: str) -> Iterator[list[str]]:
    f = _with_retry(lambda: fs.open(path, "rb", block_size=16 * 1024 * 1024), path)
    with f:
        pf = _with_retry(lambda: pq.ParquetFile(f), path)
        if column not in pf.schema_arrow.names:
            raise SystemExit(f"error: column {column!r} not in {path}; columns: {pf.schema_arrow.names}")
        for rg in range(pf.num_row_groups):
            table = _with_retry(lambda: pf.read_row_group(rg, columns=[column]), f"{path} row group {rg}")
            yield [t for t in table.column(column).to_pylist() if isinstance(t, str)]


def _json_lines_groups(fs: HfFileSystem, path: str, column: str, group: int = 5000) -> Iterator[list[str]]:
    """Streams the file (gzip decompressed on the fly), so large shards are never held in memory."""
    f = _with_retry(lambda: fs.open(path, "rb", block_size=16 * 1024 * 1024), path)
    with f:
        binary = gzip.GzipFile(fileobj=f) if path.endswith(".gz") else f
        yield from _batched_json_lines(io.TextIOWrapper(binary, encoding="utf-8"), column, group)


def _batched_json_lines(lines: Iterable[str], column: str, group: int) -> Iterator[list[str]]:
    batch: list[str] = []
    for line in lines:
        if not line.strip():
            continue
        value = json.loads(line).get(column)
        if isinstance(value, str):
            batch.append(value)
        if len(batch) == group:
            yield batch
            batch = []
    if batch:
        yield batch


def stream_texts(paths: Iterable[str], column: str = "text", skip_chars: int = 0) -> Iterator[str]:
    """Yield texts from the shards in order, dropping whole leading groups until
    skip_chars characters were passed (so a held-out prefix and a training remainder
    taken with a larger skip never overlap)."""
    fs = HfFileSystem()
    seen = 0
    for path in paths:
        groups = _parquet_groups(fs, path, column) if path.endswith(".parquet") else _json_lines_groups(fs, path, column)
        for texts in groups:
            if seen < skip_chars:
                seen += sum(len(t) for t in texts)
                continue
            yield from texts


def write_jsonl(texts: Iterator[str], out: Path, target_chars: int, min_chars: int = 1) -> int:
    total = 0
    with out.open("w", encoding="utf-8") as fo:
        for t in texts:
            if len(t) < min_chars:
                continue
            fo.write(json.dumps({"text": t}, ensure_ascii=False) + "\n")
            total += len(t)
            if total >= target_chars:
                break
    return total
