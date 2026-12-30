# File: roen_tokenizer/ro_morph.py
"""Romanian morphology from Universal Dependencies treebanks (CoNLL-U).

A word form is split into stem | ending at the longest common prefix of form and lemma:
drumurilor (lemma drum) -> drum|urilor, casele (lemma casă) -> cas|ele, merg (lemma merge) ->
no split (empty ending). Only nouns, adjectives and verbs with a stem of 3+ letters, an
alphabetic ending of 1..7 letters, and a lemma tail of at most 2 letters are used; other
alternations (fată -> fete) are skipped.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
from pathlib import Path

POS = {"NOUN", "ADJ", "VERB"}
MIN_STEM = 3
MAX_ENDING = 7
MAX_LEMMA_TAIL = 2


def read_conllu(path: Path) -> Iterator[tuple[str, str, str]]:
    """Yield (form, lemma, upos) for every word token (multi-word ranges skipped)."""
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip() or line.startswith("#"):
                continue
            cols = line.rstrip("\n").split("\t")
            if len(cols) < 4 or "-" in cols[0] or "." in cols[0]:
                continue
            yield cols[1], cols[2], cols[3]


def stem_split(form: str, lemma: str, upos: str) -> tuple[str, str] | None:
    """(stem, ending) for a lowercase inflected form, or None when it does not qualify."""
    if upos not in POS or not form.isalpha() or not form.islower():
        return None
    lemma = lemma.lower()
    n = 0
    while n < min(len(form), len(lemma)) and form[n] == lemma[n]:
        n += 1
    stem, ending = form[:n], form[n:]
    if len(stem) < MIN_STEM or not ending or len(ending) > MAX_ENDING or len(lemma) - n > MAX_LEMMA_TAIL:
        return None
    return stem, ending


def lexicon(paths: list[Path]) -> tuple[Counter[str], Counter[str]]:
    """Ending and stem frequencies from the given CoNLL-U files."""
    endings: Counter[str] = Counter()
    stems: Counter[str] = Counter()
    for p in paths:
        for form, lemma, upos in read_conllu(p):
            split = stem_split(form, lemma, upos)
            if split:
                stems[split[0]] += 1
                endings[split[1]] += 1
    return endings, stems
