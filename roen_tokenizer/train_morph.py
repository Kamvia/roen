# File: roen_tokenizer/train_morph.py
"""Morphology-aware Unigram and hybrid Unigram tokenizers for Romanian.

    python -I roen_tokenizer/train_morph.py --mix mixes/ro.toml --ud UD_Romanian-RRT \
        --vocab-size 32000 --whole-words 0     --out models/ro-morph-unigram-32k   # morphology-aware
    python -I roen_tokenizer/train_morph.py --mix mixes/ro.toml --ud UD_Romanian-RRT \
        --vocab-size 32000 --whole-words 20000 --out models/ro-hybrid-32k          # hybrid

Candidate vocabulary
- statistical pieces: a standard Unigram trained on the same sample at --stat-size
- endings: Romanian inflectional endings from the UD train/dev splits (kept: never pruned)
- stems: stems induced from the corpus, a word minus a known ending, kept when the stem is
  attested with at least two different endings (a paradigm), most frequent first
- whole words (hybrid only): the most frequent words of the corpus

The candidates are re-estimated by Viterbi (hard-EM) training over the corpus word counts:
each round segments every word with the current scores, sets each piece's score to the log of
its usage share, and prunes the least-used pieces until the target size is reached. Pieces
compete on usage, so nothing forces a token to be a morpheme; endings and stems only make a
morphological split available when a word is not common enough to stay whole.
The tokenizer uses the same normalizer, pre-tokenizer and byte-level alphabet as roen.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build import N_SPECIAL, build_tokenizer, special_tokens, write_hf_config  # noqa: E402
from mix import interleave, leftovers, load_mix, summary  # noqa: E402
from train import layout  # noqa: E402
from ro_morph import lexicon  # noqa: E402

BYTE = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
DECODE = decoders.ByteLevel()
MIN_ENDING_COUNT = 20
SPECIAL_SCORE = -100.0


def to_bytes(text: str) -> str:
    return "".join(p for p, _ in BYTE.pre_tokenize_str(text))


def word_counts(tok: Tokenizer, docs, stats: dict) -> Counter[str]:
    """Pre-token counts, exactly as the final tokenizer will see them (byte-level strings)."""
    counts: Counter[str] = Counter()
    for doc in docs:
        counts.update(p for p, _ in tok.pre_tokenizer.pre_tokenize_str(tok.normalizer.normalize_str(doc)))
    stats["word_types"] = len(counts)
    stats["word_tokens"] = sum(counts.values())
    return counts


def with_layout(mix, stats: dict):
    """The mix documents followed by layout snippets cut from leftovers, as in train.py."""
    def after():
        yield from layout(leftovers(mix), mix.layout_docs, stats)
    return itertools.chain(interleave(mix), after())


def induce_stems(counts: Counter[str], endings: list[str], limit: int) -> list[str]:
    """Stems (with optional leading space, byte-level) attested with 2+ known endings."""
    by_len = sorted(endings, key=len, reverse=True)
    support: dict[str, set[str]] = defaultdict(set)
    freq: Counter[str] = Counter()
    for piece, n in counts.items():
        text = DECODE.decode([piece])
        lead = " " if text.startswith(" ") else ""
        core = text[len(lead):]
        if not core.isalpha() or not core.islower():
            continue
        for e in by_len:
            if core.endswith(e) and len(core) - len(e) >= 3:
                stem = lead + core[: -len(e)]
                support[stem].add(e)
                freq[stem] += n
                break
    ranked = [s for s, _ in freq.most_common() if len(support[s]) >= 2]
    return [to_bytes(s) for s in ranked[:limit]]


def viterbi_counts(pieces: list[tuple[str, float]], counts: Counter[str]) -> list[int]:
    model = Tokenizer(models.Unigram(pieces, unk_id=None, byte_fallback=False))
    words = list(counts)
    usage = [0] * len(pieces)
    for i in range(0, len(words), 20000):
        batch = words[i:i + 20000]
        for w, enc in zip(batch, model.encode_batch(batch, add_special_tokens=False)):
            n = counts[w]
            for t in enc.ids:
                usage[t] += n
    return usage


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mix", type=Path, required=True)
    ap.add_argument("--ud", type=Path, required=True, help="UD_Romanian-RRT directory (train/dev used)")
    ap.add_argument("--vocab-size", type=int, required=True)
    ap.add_argument("--stat-size", type=int, default=None, help="size of the statistical Unigram (default 1.5x)")
    ap.add_argument("--stems", type=int, default=25000, help="induced stems added as candidates")
    ap.add_argument("--whole-words", type=int, default=0, help="most frequent words added as candidates (hybrid)")
    ap.add_argument("--no-morph", action="store_true", help="control: no endings or stems, same re-estimation")
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--max-chars", type=int, default=None)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    target = args.vocab_size - N_SPECIAL
    if target <= 1000:
        sys.exit("error: --vocab-size too small")

    mix = load_mix(args.mix, args.max_chars)
    base = build_tokenizer("o200k", "ro", "unigram")
    stats: dict = {}
    counts = word_counts(base, with_layout(mix, stats), stats)
    print(f"words: {stats['word_types']} types, {stats['word_tokens']} tokens", flush=True)

    # 1. statistical candidates: a standard Unigram on the same word counts
    stat_size = args.stat_size or int(args.vocab_size * 1.5)
    stat = build_tokenizer("o200k", "ro", "unigram")
    trainer = trainers.UnigramTrainer(vocab_size=stat_size, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                                      unk_token=None, max_piece_length=16, shrinking_factor=0.75, show_progress=False)
    stat.train_from_iterator(with_layout(load_mix(args.mix, args.max_chars), {}), trainer=trainer)
    stat_pieces = {p: s for p, s in json.loads(stat.to_str())["model"]["vocab"]}

    # 2. morphological candidates from UD train/dev and the corpus
    ud = args.ud
    end_counts, _ = lexicon([next(ud.glob("*-ud-train.conllu")), next(ud.glob("*-ud-dev.conllu"))])
    endings_text = [] if args.no_morph else [e for e, n in end_counts.items() if n >= MIN_ENDING_COUNT]
    endings = {to_bytes(e) for e in endings_text}
    stems = [] if args.no_morph else induce_stems(counts, endings_text, args.stems)
    words = [w for w, _ in counts.most_common(args.whole_words * 2)
             if DECODE.decode([w]).strip().isalpha()][: args.whole_words]
    print(f"candidates: {len(stat_pieces)} statistical, {len(endings)} endings, {len(stems)} stems, "
          f"{len(words)} whole words", flush=True)

    alphabet = set(pre_tokenizers.ByteLevel.alphabet())
    keep = alphabet | endings
    median = sorted(stat_pieces.values())[len(stat_pieces) // 2]
    pool: dict[str, float] = dict(stat_pieces)
    for p in list(endings) + stems + words + list(alphabet):
        pool.setdefault(p, median)

    # 3. Viterbi re-estimation with pruning to the target size
    sizes = [max(target, int(len(pool) * (target / len(pool)) ** ((r + 1) / (args.rounds - 2))))
             for r in range(args.rounds - 2)] + [target, target]
    for r, size in enumerate(sizes):
        pieces = list(pool.items())
        usage = viterbi_counts(pieces, counts)
        total = sum(usage) or 1
        scored = [(p, u) for (p, _), u in zip(pieces, usage)]
        must = [(p, u) for p, u in scored if p in keep]
        rest = sorted((x for x in scored if x[0] not in keep), key=lambda x: -x[1])
        chosen = must + [x for x in rest if x[1] > 0][: max(0, size - len(must))]
        pool = {p: math.log((u + 0.5) / total) for p, u in chosen}
        print(f"round {r + 1}: {len(pool)} pieces", flush=True)

    # 4. final tokenizer: specials first (IDs 0..127), then pieces
    final_pieces = [(t, SPECIAL_SCORE) for t in special_tokens()] + sorted(pool.items(), key=lambda x: -x[1])
    tok = Tokenizer(models.Unigram(final_pieces, unk_id=None, byte_fallback=False))
    tok.normalizer = base.normalizer
    tok.pre_tokenizer = base.pre_tokenizer
    tok.decoder = base.decoder
    tok.add_special_tokens(special_tokens())
    for i, t in enumerate(special_tokens()):
        if tok.token_to_id(t) != i:
            sys.exit(f"error: special token {t} has ID {tok.token_to_id(t)}, expected {i}")

    args.out.mkdir(parents=True, exist_ok=True)
    tok.save(str(args.out / "tokenizer.json"))
    write_hf_config(args.out)
    shutil.copyfile(args.mix, args.out / "mix.toml")
    in_vocab = set(pool)
    kind = "unigram-reestimated" if args.no_morph else ("unigram-hybrid" if args.whole_words else "unigram-morph")
    manifest = {"vocab_size": tok.get_vocab_size(), "model": kind,
                "pattern": "o200k", "normalizer": "ro", "special_tokens": N_SPECIAL,
                "candidates": {"statistical": len(stat_pieces), "endings": len(endings), "stems": len(stems),
                               "whole_words": len(words)},
                "kept": {"endings": len(endings & in_vocab), "stems": sum(s in in_vocab for s in stems),
                         "whole_words": sum(w in in_vocab for w in words)},
                **stats, **summary(mix)}
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: manifest[k] for k in ("vocab_size", "model", "candidates", "kept")}))


if __name__ == "__main__":
    main()
