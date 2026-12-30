# File: roen_tokenizer/build_entities.py
"""Build a clitic entity inventory from the document sample of a training mix.

    python -I roen_tokenizer/build_entities.py --mix mixes/ro-en-80m.toml --min-count 5 --out entities/ro-en-80m.json
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from clitics import Inventory  # noqa: E402
from mix import interleave, load_mix  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mix", type=Path, required=True)
    ap.add_argument("--max-chars", type=int, default=None)
    ap.add_argument("--min-count", type=int, default=5)
    ap.add_argument("--max-entities", type=int, default=4000)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.min_count < 1 or args.max_entities < 1:
        sys.exit("error: --min-count and --max-entities must be positive")
    if not args.mix.is_file():
        sys.exit(f"error: mix file not found: {args.mix}")
    inv = Inventory.build(interleave(load_mix(args.mix, args.max_chars)), args.min_count, args.max_entities)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    inv.save(args.out)
    proclitic = sum(1 for e in inv.entities if not e.startswith("-"))
    print(f"entities {len(inv.entities)} (proclitic {proclitic}, enclitic {len(inv.entities) - proclitic})"
          f" occurrences {sum(inv.counts.values())}")


if __name__ == "__main__":
    main()
