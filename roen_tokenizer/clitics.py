# File: roen_tokenizer/clitics.py
"""Romanian clitic entities: detect clitic clusters and replace each with one invariant unit.

Two kinds of unit, both from a closed class:
- proclitic cluster: every hyphen-joined part is a function word (s-a, l-am, într-o, n-am, mi-l,
  să-şi, de-a); the whole cluster becomes one entity;
- enclitic tail: an open-class host followed by clitics (spune-mi, dându-i-le); the host stays an
  ordinary word and the tail (-mi, -i-le) becomes one entity.

An entity is the same unit wherever it appears. What differs between occurrences is carried by
marker units placed before it, so encoding is lossless:
- capitalisation: first letter upper (S-a) or all upper (S-A);
- diacritics missing (si-a for şi-a, sa-l for să-l);
- spacing before a proclitic cluster, when it differs from the default rule (a space, unless the
  cluster starts the text or follows whitespace or an opening bracket or quote).

Units are written as private-use-delimited strings (U+E000 ... U+E001), registered as special
tokens in the tokenizer, so they are never split. Input text containing U+E000 or U+E001 is
rejected, so no input can forge a unit.
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

OPEN, CLOSE = "\ue000", "\ue001"
COMMA_TO_CEDILLA = str.maketrans({"\u0219": "\u015f", "\u0218": "\u015e", "\u021b": "\u0163", "\u021a": "\u0162"})
STRIP = str.maketrans("ăâîşţĂÂÎŞŢșțȘȚ", "aaistAAISTstST")

MARK_CAP, MARK_UPPER, MARK_NODIAC, MARK_SPACE, MARK_NOSPACE = "^", "^^", "~", "+", "_"
MARKERS: tuple[str, ...] = (MARK_CAP, MARK_UPPER, MARK_NODIAC, MARK_SPACE, MARK_NOSPACE)

# Function words that may form a proclitic cluster (all parts must be in this set).
PRO_PARTS: frozenset[str] = frozenset(
    {
        # weak pronouns (accusative, dative, reflexive), full and short
        "m", "mă", "mi", "îmi", "te", "ţi", "îţi", "l", "îl", "i", "îi", "o", "s", "se", "şi", "îşi",
        "ne", "ni", "v", "vă", "vi", "le", "li",
        # negation
        "n", "nu",
        # auxiliaries: perfect, conditional, future
        "am", "ai", "a", "aţi", "au", "aş", "ar",
        # particles, complementizers, wh-words
        "să", "c", "că", "ce", "cine", "care", "unde", "cum", "cât", "când", "dacă", "până", "pân",
        # prepositions and their short forms (n = în)
        "de", "pe", "la", "într", "dintr", "printr", "prin", "din",
        # articles and indefinites
        "un", "una", "unei", "unui", "unor", "al", "ale", "alt", "alte",
        # copula short forms (care-i = care e, nu-s = nu sunt)
        "e",
    }
)
# Clitics that may follow an open-class host (imperative, gerund, nouns with possessive dative).
# Auxiliaries are excluded so ordinals such as "a II-a" are never split.
ENC_PARTS: frozenset[str] = frozenset(
    {"mi", "ţi", "i", "l", "o", "le", "ne", "vă", "v", "se", "şi", "mă", "te", "ni", "vi", "li", "s"}
)
# Diacritic-less spellings restored inside clusters; "ca" is left alone (ca-n = like in).
RESTORE: dict[str, str] = {
    p.translate(STRIP): p
    for p in PRO_PARTS | ENC_PARTS
    if p.translate(STRIP) != p and p != "că"
}
ROMAN = re.compile(r"^[IVXLCDM]+$")
HYPHENATED = re.compile(r"(?<![\w\-])[^\W\d_]+(?:-[^\W\d_]+)+(?![\w\-])")
OPENERS = frozenset("([{„\"«'“‘")
UNIT = re.compile(OPEN + r"([^" + OPEN + CLOSE + r"]+)" + CLOSE)


def unit(content: str) -> str:
    return f"{OPEN}{content}{CLOSE}"


def normalize(text: str) -> str:
    """Same normalization as the roen tokenizer: NFC + comma-below -> cedilla (twice, as there)."""
    for _ in range(2):
        text = unicodedata.normalize("NFC", text).translate(COMMA_TO_CEDILLA)
    return text


def _canonical_parts(parts: list[str], allowed: frozenset[str]) -> list[str] | None:
    out = []
    for p in parts:
        low = p.lower()
        if low in allowed:
            out.append(low)
        elif low in RESTORE and RESTORE[low] in allowed:
            out.append(RESTORE[low])
        else:
            return None
    return out


def _case_marker(surface: str) -> str | None:
    """'' for lower case, MARK_CAP for a capital first letter, MARK_UPPER for all caps, None otherwise."""
    letters = [c for c in surface if c.isalpha()]
    if all(c.islower() for c in letters):
        return ""
    if len(letters) > 1 and all(c.isupper() for c in letters):
        return MARK_UPPER
    if letters[0].isupper() and all(c.islower() for c in letters[1:]):
        return MARK_CAP
    return None


def _diacritic_marker(surface: str, canonical: str) -> str | None:
    low = surface.lower()
    if low == canonical:
        return ""
    if low == canonical.translate(STRIP):
        return MARK_NODIAC
    return None


def _apply_case(text: str, case: str) -> str:
    if case == MARK_UPPER:
        return text.upper()
    if case == MARK_CAP:
        i = next((k for k, c in enumerate(text) if c.isalpha()), 0)
        return text[:i] + text[i:i + 1].upper() + text[i + 1:]
    return text


@dataclass(frozen=True)
class Match:
    start: int          # offset of the entity surface in the text
    end: int
    canonical: str      # "s-a" (proclitic) or "-mi-l" (enclitic tail)
    case: str
    nodiac: str
    proclitic: bool


def find_clusters(text: str) -> list[Match]:
    """Clitic units in normalized text, left to right, non-overlapping."""
    found: list[Match] = []
    for m in HYPHENATED.finditer(text):
        surface = m.group(0)
        parts = surface.split("-")
        pro = _canonical_parts(parts, PRO_PARTS)
        if pro is not None:
            canonical = "-".join(pro)
            case, nod = _case_marker(surface), _diacritic_marker(surface, canonical)
            if case is not None and nod is not None:
                found.append(Match(m.start(), m.end(), canonical, case, nod, True))
            continue
        # enclitic tail: longest run of trailing parts in ENC_PARTS, host keeps at least one part
        k = len(parts)
        while k > 1 and _canonical_parts([parts[k - 1]], ENC_PARTS) is not None:
            k -= 1
        if k == len(parts):
            continue
        host = parts[k - 1]
        if ROMAN.match(host) or len(host) < 2:
            continue
        tail_parts = _canonical_parts(parts[k:], ENC_PARTS)
        if tail_parts is None:
            continue
        tail_surface = "-" + "-".join(parts[k:])
        canonical = "-" + "-".join(tail_parts)
        case, nod = _case_marker(tail_surface), _diacritic_marker(tail_surface, canonical)
        if case is None or nod is None:
            continue
        start = m.start() + len("-".join(parts[:k]))
        found.append(Match(start, m.end(), canonical, case, nod, False))
    return found


def _default_space(prev: str | None) -> bool:
    """Whether a proclitic entity is preceded by a space when no marker says otherwise."""
    return prev is not None and not prev.isspace() and prev not in OPENERS


@dataclass
class Inventory:
    entities: list[str]
    counts: dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self._set = frozenset(self.entities)

    def __contains__(self, canonical: str) -> bool:
        return canonical in self._set

    def special_tokens(self) -> list[str]:
        """Marker units first, then entity units, in a fixed order."""
        return [unit(m) for m in MARKERS] + [unit(e) for e in self.entities]

    def save(self, path: Path) -> None:
        payload = {"format": "roen-clitic-entities-v1", "markers": list(MARKERS), "entities": self.entities,
                   "counts": self.counts}
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "Inventory":
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("format") != "roen-clitic-entities-v1" or tuple(data.get("markers", ())) != MARKERS:
            raise ValueError(f"unsupported entity inventory: {path}")
        entities = data["entities"]
        if not all(isinstance(e, str) and e and OPEN not in e and CLOSE not in e for e in entities):
            raise ValueError(f"invalid entity in {path}")
        return cls(entities, data.get("counts", {}))

    @classmethod
    def build(cls, texts: Iterable[str], min_count: int, max_entities: int) -> "Inventory":
        counts: Counter[str] = Counter()
        for t in texts:
            counts.update(m.canonical for m in find_clusters(normalize(t)))
        kept = [(e, n) for e, n in counts.most_common() if n >= min_count][:max_entities]
        return cls([e for e, _ in kept], {e: n for e, n in kept})


class UnsafeInputError(ValueError):
    pass


def preprocess(text: str, inv: Inventory) -> str:
    """Normalized text with clitic clusters replaced by marker and entity units (lossless)."""
    if OPEN in text or CLOSE in text:
        raise UnsafeInputError("input contains reserved private-use characters U+E000/U+E001")
    text = normalize(text)
    out: list[str] = []
    pos = 0
    for m in find_clusters(text):
        if m.canonical not in inv:
            continue
        prefix = text[pos:m.start]
        markers: list[str] = []
        if m.proclitic:
            had_space = prefix.endswith(" ")
            body = prefix[:-1] if had_space else prefix
            k = m.start - (2 if had_space else 1)
            prev = text[k] if k >= 0 else None
            if had_space != _default_space(prev):
                markers.append(MARK_SPACE if had_space else MARK_NOSPACE)
            prefix = body
        out.append(prefix)
        if m.case:
            markers.append(m.case)
        if m.nodiac:
            markers.append(m.nodiac)
        out.append("".join(unit(x) for x in markers) + unit(m.canonical))
        pos = m.end
    out.append(text[pos:])
    return "".join(out)


def postprocess(text: str) -> str:
    """Inverse of preprocess: units back to surface text."""
    out: list[str] = []
    pending: list[str] = []
    last: str | None = None
    pos = 0
    for m in UNIT.finditer(text):
        chunk = text[pos:m.start()]
        out.append(chunk)
        if chunk:
            last = chunk[-1]
        pos = m.end()
        content = m.group(1)
        if content in MARKERS:
            pending.append(content)
            continue
        surface = content
        if MARK_NODIAC in pending:
            surface = surface.translate(STRIP)
        case = MARK_UPPER if MARK_UPPER in pending else MARK_CAP if MARK_CAP in pending else ""
        surface = _apply_case(surface, case)
        if not content.startswith("-"):
            space = _default_space(last)
            if MARK_SPACE in pending:
                space = True
            elif MARK_NOSPACE in pending:
                space = False
            if space:
                surface = " " + surface
        out.append(surface)
        last = surface[-1]
        pending = []
    out.append(text[pos:])
    return "".join(out)


class EntityTokenizer:
    """A roen tokenizer.json trained with clitic entities, plus its entity inventory."""

    def __init__(self, tokenizer: "Tokenizer", inventory: Inventory) -> None:  # noqa: F821
        self.tok = tokenizer
        self.inv = inventory
        for t in inventory.special_tokens():
            if tokenizer.token_to_id(t) is None:
                raise ValueError(f"tokenizer lacks entity unit {t!r}")

    @classmethod
    def from_dir(cls, model_dir: Path) -> "EntityTokenizer":
        from tokenizers import Tokenizer

        return cls(Tokenizer.from_file(str(model_dir / "tokenizer.json")), Inventory.load(model_dir / "entities.json"))

    def get_vocab_size(self) -> int:
        return self.tok.get_vocab_size()

    def encode(self, text: str) -> list[int]:
        return self.tok.encode(preprocess(text, self.inv), add_special_tokens=False).ids

    def encode_batch(self, texts: list[str]) -> list[list[int]]:
        encs = self.tok.encode_batch([preprocess(t, self.inv) for t in texts], add_special_tokens=False)
        return [e.ids for e in encs]

    def decode(self, ids: list[int]) -> str:
        return postprocess(self.tok.decode(ids, skip_special_tokens=False))
