# File: roen_tokenizer/superbpe.py
"""Stage 2 of a SuperBPE-style tokenizer: learn merges across word boundaries on top of a
trained stage-1 tokenizer (see Liu et al. 2025, "SuperBPE: Space Travel for Language Models").

    python -I roen_tokenizer/superbpe.py --stage1 models/stage1-180k --mix mixes/en.toml \
        --chars 150000000 --extra 20000 --max-words 6 --out models/en-sb-200k

How it works
1. Text is cut into stage-2 pieces: phrases (words joined by single spaces, punctuation
   included), digit groups of up to three, whitespace runs, and newline runs. Digits,
   newlines and whitespace runs stay separate pieces, so numbers and layout tokenize exactly
   as in stage 1.
2. Each phrase is tokenized by the stage-1 tokenizer and every stage-1 token is mapped to one
   private character, so a phrase becomes a string with one character per stage-1 token.
3. A standard BPE trainer learns --extra merges over those strings; --max-words caps a new
   token at that many stage-1 tokens.
4. The new merges are mapped back to byte-level strings and appended after the stage-1 merges;
   the final pre-tokenizer cuts text into the same stage-2 pieces. Every input still
   round-trips byte for byte.

A stage-1 tokenizer trained with clitic entities (its directory holds entities.json) gives an
entity SuperBPE: the stage-2 text is preprocessed with the same inventory, phrases are cut at
every special token (entity units stay single tokens and are never merged), and entities.json is
copied, so the result is used through clitics.EntityTokenizer.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections.abc import Iterator
from pathlib import Path

from tokenizers import Regex, Tokenizer, models, pre_tokenizers, trainers

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build import write_hf_config  # noqa: E402
from clitics import Inventory, UnsafeInputError, preprocess  # noqa: E402
from mix import interleave, load_mix, summary  # noqa: E402

# Order matters: newline runs, then digit groups, then whitespace runs (2+), then phrases.
STAGE2_PATTERN = (
    r"\s*[\r\n]+"
    r"|\p{N}{1,3}"
    r"|[^\S\r\n]{2,}"
    r"|(?:[^\S\r\n]?[^\s\p{N}]+)+"
    r"|\s"
)
BASE = 0x20000  # stage-1 token id i is represented by chr(BASE + i) during stage-2 training
BATCH = 4096


def stage2_pre_tokenizer() -> pre_tokenizers.PreTokenizer:
    return pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(STAGE2_PATTERN), behavior="isolated"),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])


def phrase_strings(stage1: Tokenizer, docs: Iterator[str], stats: dict,
                   specials: frozenset[int] = frozenset()) -> Iterator[str]:
    """Yield each multi-token phrase as a string of mapped stage-1 token characters; runs are cut
    at special-token ids, which never take part in a merge."""
    splitter = pre_tokenizers.Split(Regex(STAGE2_PATTERN), behavior="isolated")
    pending: list[str] = []
    seen: set[int] = set()
    n_phrases = n_tokens = 0

    def flush() -> Iterator[str]:
        nonlocal n_phrases, n_tokens
        for enc in stage1.encode_batch(pending, add_special_tokens=False):
            run: list[int] = []
            for i in enc.ids + [-1]:
                if i >= 0 and i not in specials:
                    run.append(i)
                    continue
                if len(run) >= 2:
                    seen.update(run)
                    n_phrases += 1
                    n_tokens += len(run)
                    yield "".join(chr(BASE + j) for j in run)
                run = []
        pending.clear()

    for doc in docs:
        for piece, _ in splitter.pre_tokenize_str(doc):
            # only phrases can gain cross-word merges; digit groups and whitespace runs are fixed
            if len(piece) > 1 and not piece.isspace() and not piece.isdigit():
                pending.append(piece)
        if len(pending) >= BATCH:
            yield from flush()
    if pending:
        yield from flush()
    stats.update(phrases=n_phrases, phrase_tokens=n_tokens, alphabet=len(seen))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage1", type=Path, required=True, help="directory with the stage-1 tokenizer.json")
    ap.add_argument("--mix", type=Path, required=True)
    ap.add_argument("--chars", type=int, default=150_000_000, help="characters of the mix used for stage 2")
    ap.add_argument("--extra", type=int, default=20_000, help="cross-word merges to add")
    ap.add_argument("--max-words", type=int, default=6, help="max stage-1 tokens in one new token")
    ap.add_argument("--min-frequency", type=int, default=2)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.extra <= 0 or args.max_words < 2:
        sys.exit("error: --extra must be > 0 and --max-words >= 2")

    stage1_path = args.stage1 / "tokenizer.json"
    stage1 = Tokenizer.from_file(str(stage1_path))
    s1 = json.loads(stage1_path.read_text(encoding="utf-8"))
    if stage1.get_vocab_size() + BASE > 0x10FFFF:
        sys.exit("error: stage-1 vocabulary too large to map to characters")

    # Stage-2 corpus: phrases from the mix, mapped to one character per stage-1 token, written
    # to disk and streamed back, so the Python side holds no copy during training.
    mix = load_mix(args.mix, args.chars)
    stats: dict = {"skipped_docs": 0}
    inv = Inventory.load(args.stage1 / "entities.json") if (args.stage1 / "entities.json").is_file() else None
    specials = frozenset(t["id"] for t in s1.get("added_tokens", []))

    def docs() -> Iterator[str]:
        for d in interleave(mix):
            if inv is None:
                yield d
                continue
            try:
                yield preprocess(d, inv)
            except UnsafeInputError:
                stats["skipped_docs"] += 1

    args.out.mkdir(parents=True, exist_ok=True)
    corpus_path = args.out / "stage2_corpus.txt"
    with corpus_path.open("w", encoding="utf-8") as f:
        for phrase in phrase_strings(stage1, docs(), stats, specials):
            f.write(phrase + "\n")
    print(f"stage-2 corpus: {stats['phrases']} phrases, {stats['phrase_tokens']} stage-1 tokens, "
          f"alphabet {stats['alphabet']}", flush=True)

    def corpus() -> Iterator[str]:
        with corpus_path.open(encoding="utf-8") as f:
            for line in f:
                yield line.rstrip("\n")

    # BPE over mapped strings. With no pre-tokenizer each phrase is one word.
    s2 = Tokenizer(models.BPE())
    trainer = trainers.BpeTrainer(
        vocab_size=stats["alphabet"] + args.extra,
        min_frequency=args.min_frequency,
        max_token_length=args.max_words,
        limit_alphabet=stats["alphabet"],
        show_progress=False,
    )
    s2.train_from_iterator(corpus(), trainer=trainer, length=stats["phrases"])
    corpus_path.unlink()
    s2_merges = json.loads(s2.to_str())["model"]["merges"]
    s2_merges = [m.split(" ", 1) if isinstance(m, str) else m for m in s2_merges]

    # Map stage-2 merges back to byte-level token strings and append them.
    id_to_tok = {i: t for t, i in s1["model"]["vocab"].items()}

    def unmap(s: str) -> str:
        return "".join(id_to_tok[ord(c) - BASE] for c in s)

    vocab = dict(s1["model"]["vocab"])
    merges = [list(m) if not isinstance(m, str) else m.split(" ", 1) for m in s1["model"]["merges"]]
    added = 0
    for a, b in s2_merges:
        left, right = unmap(a), unmap(b)
        tok = left + right
        merges.append([left, right])
        if tok not in vocab:
            vocab[tok] = len(vocab)
            added += 1
    s1["model"]["vocab"] = vocab
    s1["model"]["merges"] = merges
    s1["pre_tokenizer"] = json.loads(stage2_pre_tokenizer().__getstate__())

    (args.out / "tokenizer.json").write_text(json.dumps(s1, ensure_ascii=False), encoding="utf-8")
    final = Tokenizer.from_file(str(args.out / "tokenizer.json"))
    write_hf_config(args.out)
    shutil.copyfile(args.mix, args.out / "mix.toml")
    if inv is not None:
        inv.save(args.out / "entities.json")
    m1 = json.loads((args.stage1 / "manifest.json").read_text(encoding="utf-8"))
    manifest = {
        "vocab_size": final.get_vocab_size(), "pattern": m1.get("pattern"), "normalizer": m1.get("normalizer"),
        "special_tokens": m1.get("special_tokens"), "stage1_vocab_size": stage1.get_vocab_size(),
        "stage2": {"merges": len(s2_merges), "new_tokens": added, "max_words": args.max_words,
                   "min_frequency": args.min_frequency, "pattern": STAGE2_PATTERN, **stats, **summary(mix)},
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in manifest.items() if k != "stage2"}), "new tokens", added)


if __name__ == "__main__":
    main()
