# File: roen_tokenizer/mix.py
"""Training-mix files: which datasets a tokenizer is trained on, and in what proportion.

A mix is a TOML file:

    [mix]
    max_chars = 560_000_000     # total characters drawn from the sources (layout text not included)
    layout_docs = 20000         # synthetic layout snippets; 0 disables them
    on_exhausted = "stop"       # "stop": end the sample when any source runs out (keeps the ratios)
                                # "redistribute": continue with the remaining sources

    [[source]]
    name = "ro-web"
    path = "data/ro_train.jsonl"   # JSONL with a "text" field; relative paths resolve against the CWD
    share = 0.7                    # fraction of max_chars; shares must sum to 1
    layout = true                  # leftover documents may feed layout snippets

Sources are interleaved document by document: the next document always comes from the
source furthest below its target share, so the running mix matches the shares at any point.
"""

from __future__ import annotations

import hashlib
import json
import re
import tomllib
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

NAME = re.compile(r"^[a-z0-9][a-z0-9_.-]{0,63}$")


@dataclass
class Source:
    name: str
    path: Path
    share: float
    layout: bool = False
    chars: int = 0
    docs: int = 0
    exhausted: bool = False
    it: Iterator[str] | None = field(default=None, repr=False)


@dataclass
class Mix:
    sources: list[Source]
    max_chars: int
    layout_docs: int
    on_exhausted: str
    sha256: str


def _docs(path: Path) -> Iterator[str]:
    with path.open(encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                text = json.loads(line)["text"]
            except (json.JSONDecodeError, KeyError, TypeError) as exc:
                raise SystemExit(f"error: {path}:{n}: expected a JSON object with a \"text\" string ({exc})") from exc
            if isinstance(text, str) and text:
                yield text


def load_mix(path: Path, max_chars: int | None = None) -> Mix:
    raw = path.read_bytes()
    try:
        cfg = tomllib.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        raise SystemExit(f"error: {path}: invalid TOML ({exc})") from exc
    head = cfg.get("mix", {})
    unknown = set(head) - {"max_chars", "layout_docs", "on_exhausted"}
    if unknown:
        raise SystemExit(f"error: {path}: unknown [mix] keys {sorted(unknown)}")
    total = int(max_chars if max_chars is not None else head.get("max_chars", 560_000_000))
    layout_docs = int(head.get("layout_docs", 20000))
    on_exhausted = head.get("on_exhausted", "stop")
    if total <= 0 or layout_docs < 0:
        raise SystemExit(f"error: {path}: max_chars must be > 0 and layout_docs >= 0")
    if on_exhausted not in ("stop", "redistribute"):
        raise SystemExit(f"error: {path}: on_exhausted must be \"stop\" or \"redistribute\"")

    sources, seen = [], set()
    for i, s in enumerate(cfg.get("source", [])):
        unknown = set(s) - {"name", "path", "share", "layout"}
        if unknown:
            raise SystemExit(f"error: {path}: source {i}: unknown keys {sorted(unknown)}")
        name = s.get("name", "")
        if not NAME.match(name) or name in seen:
            raise SystemExit(f"error: {path}: source {i}: name must be unique, lowercase [a-z0-9_.-], got {name!r}")
        seen.add(name)
        share = s.get("share")
        if not isinstance(share, (int, float)) or not 0 < share <= 1:
            raise SystemExit(f"error: {path}: source {name}: share must be in (0, 1]")
        src_path = Path(s.get("path", ""))
        if not src_path.is_file():
            raise SystemExit(f"error: {path}: source {name}: file not found: {src_path}")
        sources.append(Source(name=name, path=src_path, share=float(share), layout=bool(s.get("layout", False))))
    if not sources:
        raise SystemExit(f"error: {path}: no [[source]] entries")
    if abs(sum(s.share for s in sources) - 1.0) > 1e-6:
        raise SystemExit(f"error: {path}: shares sum to {sum(s.share for s in sources):.6f}, expected 1")
    return Mix(sources, total, layout_docs, on_exhausted, hashlib.sha256(raw).hexdigest())


def interleave(mix: Mix) -> Iterator[str]:
    """Yield documents until max_chars, always from the source furthest below its share."""
    for s in mix.sources:
        s.it = _docs(s.path)
    drawn = 0
    while drawn < mix.max_chars:
        live = [s for s in mix.sources if not s.exhausted]
        if not live:
            break
        weight = sum(s.share for s in live)
        src = min(live, key=lambda s: s.chars - (s.share / weight) * drawn)
        text = next(src.it, None)
        if text is None:
            src.exhausted = True
            print(f"warning: source {src.name} exhausted after {src.chars} chars", flush=True)
            if mix.on_exhausted == "stop":
                break
            continue
        src.chars += len(text)
        src.docs += 1
        drawn += len(text)
        yield text


def leftovers(mix: Mix) -> list[Iterator[str]]:
    """Unread documents of layout-enabled sources (never double-counted with the main sample)."""
    return [s.it for s in mix.sources if s.layout and s.it is not None and not s.exhausted]


def summary(mix: Mix) -> dict:
    drawn = sum(s.chars for s in mix.sources) or 1
    return {
        "mix_sha256": mix.sha256,
        "max_chars": mix.max_chars,
        "on_exhausted": mix.on_exhausted,
        "sources": [{"name": s.name, "path": str(s.path), "target_share": s.share,
                     "actual_share": round(s.chars / drawn, 4), "chars": s.chars, "docs": s.docs,
                     "exhausted": s.exhausted} for s in mix.sources],
    }
