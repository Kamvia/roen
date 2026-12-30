# File: roen_tokenizer/clitics.py
"""Romanian clitic entities: detect clitic clusters and replace each with one invariant unit.

Two kinds of unit, both from closed classes:
- proclitic cluster: every joined part is a function word (s-a, l-am, într-o, n-am, mi-l, să-și,
  de-a); the whole cluster becomes one unit;
- elision prefix: a function word joined to an open-class word whose first sound is dropped or
  merged (de-aia, pe-acolo, n-are, la-nceput, într-însul); the prefix (de-, n-) becomes one unit
  and the word stays ordinary text.

Clitics after an open-class word (spune-mi, dându-i-le, văzutu-l-am) get no unit: the roen
pre-tokenizer already keeps each one as its own token (-mi, -i, -le, -l, -am), identical in every
context, so a unit would only rename it.

Which units exist is decided by Romanian grammar, not by frequency: grammar_units() generates
every well-formed cluster and prefix of the closed class, so a cluster that is rare in the
training text is still one unit. Clusters seen in the training text but not generated are added
on top (Inventory.build).

Two encodings, both lossless:
- variants (default): every written form of a unit is its own single token (l-am, L-am, L-AM,
  si-a for și-a), so a clitic cluster always costs exactly one token; only the rare joining marks
  and unusual spacing below get a marker;
- markers: one token per unit, the same wherever it appears, and what differs between occurrences
  is carried by marker units placed before it.
Markers:
- capitalisation: first letter upper (S-a) or all upper (S-A);
- diacritics missing (si-a for și-a, sa-l for să-l);
- the joining mark, when it is not the ASCII hyphen: U+2010 hyphen, U+2011 non-breaking hyphen,
  U+2013 en dash, and for whole clusters the apostrophe of the old spelling (s'a, într'o);
- spacing before a proclitic unit, when it differs from the default rule (a space, unless the
  unit starts the text or follows whitespace or an opening bracket or quote).

Units are written in one of two forms:
- special tokens: private-use-delimited strings (U+E000 ... U+E001) registered as special tokens,
  never split and never merged with anything around them;
- code points (Inventory.codepoints): each unit or marker is one code point of the Supplementary
  Private Use Area-A (U+F0000 + its index), an ordinary vocabulary token that the pre-tokenizer
  keeps alone (build.with_pua_units). Only this form lets a multi-word (SuperBPE) stage merge a
  unit with its neighbours, so "s-a dus" can become one token while s-a, S-a and si-a stay the
  same unit underneath.
Input text containing U+E000, U+E001 or any Private Use Area-A code point is rejected, so no
input can forge a unit.
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from itertools import product
from pathlib import Path

FORMAT = "roen-clitic-entities-v4"
OPEN, CLOSE = "\ue000", "\ue001"
CEDILLA_TO_COMMA = str.maketrans({"\u015f": "\u0219", "\u015e": "\u0218", "\u0163": "\u021b", "\u0162": "\u021a"})
STRIP = str.maketrans("ăâîșțĂÂÎȘȚ", "aaistAAIST")

HYPHEN = "-"
APOSTROPHES = ("'", "\u2019")
DASH_VARIANTS = ("\u2010", "\u2011", "\u2013")
SEPARATORS = (HYPHEN,) + DASH_VARIANTS + APOSTROPHES

MARK_CAP, MARK_UPPER, MARK_NODIAC, MARK_SPACE, MARK_NOSPACE = "^", "^^", "~", "+", "_"
# Word-case markers: an ordinary word that is mostly written in lower case, written here with a capital
# (sentence start) or in all caps, is replaced by the marker plus its lower-case form, so the word keeps
# the token it has mid-sentence. The marker goes before the word's leading space: " Ajută" -> w^ + " ajută".
# With no space before the word (start of text or line, after a bracket or quote) the _ markers add the
# space that a mid-sentence word has, and decoding removes it: "Ajută" -> w^_ + " ajută".
MARK_WCAP, MARK_WUPPER, MARK_WCAP0, MARK_WUPPER0 = "w^", "w^^", "w^_", "w^^_"
MARKERS: tuple[str, ...] = ((MARK_CAP, MARK_UPPER, MARK_NODIAC, MARK_SPACE, MARK_NOSPACE) + DASH_VARIANTS + APOSTROPHES
                            + (MARK_WCAP, MARK_WUPPER, MARK_WCAP0, MARK_WUPPER0))
WORD_RUN = re.compile(r"[^\W\d_]+")
JOINERS = frozenset("-\u2010\u2011\u2013'\u2019")

# ---------------------------------------------------------------- closed classes (canonical forms)

ACC = ("m", "te", "l", "i", "ne", "v", "le", "s")            # short accusative / reflexive before an auxiliary
DAT = ("mi", "ți", "i", "ne", "v", "le", "și")               # short dative before an auxiliary
DAT2 = ("mi", "ți", "i", "ni", "vi", "li", "și")             # dative before an accusative pronoun
ACC2 = ("l", "o", "i", "le")                                 # accusative after a dative pronoun
AUX = ("am", "ai", "a", "ați", "au", "aș", "ar")             # perfect and conditional auxiliaries
WH = ("ce", "cine", "care", "unde", "cum", "cât", "când", "dacă", "de")
ART = ("un", "o", "una", "unul", "unei", "unui", "unor")
PREP_TR = ("într", "dintr", "printr")
# function words that elide into the following open-class word (de-aia, pe-acolo, n-are, la-nceput)
# Elisions into a demonstrative or a deictic adverb are whole units (de-aia, p-aici, pân-acum): the
# joined word is itself from a closed class. Elisions into an open-class word keep only the prefix.
ELIDE_WHOLE = ("de", "d", "pe", "p", "pân", "până", "într", "dintr", "printr")
DEICTIC = ("aia", "ăia", "ăla", "ălea", "asta", "ăsta", "astea", "ăștia", "aceea", "aceasta", "acesta",
           "aceia", "acelea", "aici", "acolo", "acum", "atunci", "abia", "aceea", "ici", "colo")
# The joined word must start with a sound the prefix elides into: a vowel after a one-letter prefix,
# a / ă / â / î / n after a longer one. So n-gram, p-value, D-Day and de-escalate stay ordinary words.
PREFIX = ("de", "pe", "la", "ca", "c", "d", "p", "n", "nu", "s", "să", "că", "ce", "într", "dintr", "printr",
          "din", "prin", "până", "pân", "mi", "ți")
VOWELS = frozenset("aeiouăâî")
ELISION_START = frozenset("aăâîn")
# d-l, d-na, d-ta, p-ța are abbreviations, not elisions
PREFIX_NOT_BEFORE = {"d": {"l", "na", "ra", "lui", "nei", "nii", "lor", "nul", "ta", "tale", "sa", "voastră", "lui"},
                     "p": {"ța", "ta"}}


def grammar_units() -> set[str]:
    """Every well-formed proclitic cluster and elision prefix of the closed class."""
    pro: set[str] = set()
    pro |= {f"{p}-{a}" for p, a in product(ACC + DAT, AUX)}                      # m-a, l-au, și-a, v-ați
    pro |= {f"{d}-{a}" for d, a in product(DAT2, ACC2)}                          # mi-l, ți-o, i-le
    pro |= {f"n-{a}" for a in AUX + ("o",)}                                      # n-am, n-o
    pro |= {f"nu-{p}" for p in ("mi", "ți", "i", "l", "s", "și")}                # nu-mi, nu-i, nu-s
    pro |= {f"să-{p}" for p in ("mi", "ți", "i", "l", "și")} | {"s-o"}           # să-mi, s-o
    pro |= {f"să-{d}-{a}" for d, a in product(("mi", "ți", "i", "și"), ACC2)}    # să-mi-l
    pro |= {f"c-{a}" for a in AUX + ("o",)}                                      # c-am, c-o
    pro |= {f"că-{p}" for p in ("i", "l", "mi", "ți", "s", "și")}                # că-i
    pro |= {f"{w}-{a}" for w, a in product(WH, AUX + ("i", "s", "e"))}           # ce-ai, care-i, cine-a
    pro |= {f"{w}-{p}" for w, p in product(WH, ("mi", "ți", "l", "o", "și"))}    # ce-mi, unde-l
    pro |= {f"{d}-{c}" for d, c in product(("mi", "ți", "i", "vi"), ("e", "s"))}  # mi-e, mi-s
    pro |= {f"{p}-{a}" for p, a in product(PREP_TR, ART)}                        # într-o, dintr-unul
    pro |= {f"{p}-{a}" for p, a in product(("de", "pe"), ART + ("a", "al", "ale"))}  # de-a, pe-un
    inf = ("l", "i", "și", "mi", "ți", "o", "le", "ne", "vă")
    pro |= {f"a-{p}" for p in inf} | {f"de-a-{p}" for p in inf}                 # a-l, de-a-și (infinitive)
    pro |= {f"{d}-{a}" for d, a in product(("ne", "v", "le"), ACC2)}            # ne-o, v-o, le-o
    pro |= {f"și-{p}" for p in ("mi", "ți", "i", "l", "o", "s", "un", "al", "ale")}  # și-mi, și-un (and + clitic)
    pro |= {f"{w}-n" for w in ("și", "e", "ce", "că", "care", "cine", "unde", "de", "pe", "până", "ca", "la",
                               "una", "dar", "iar", "sau")}                         # și-n, ce-n (n = în)
    pro |= {f"{w}-{a}" for w, a in product(("c", "e", "că"), ("un", "o"))}       # c-un, e-o
    pro |= {f"{p}-{a}" for p, a in product(PREP_TR, ("a", "al", "ai", "ale", "alt", "alta", "alte", "altul"))}
    pro |= {f"pe-{a}" for a in ("ai", "alt", "alte")}                            # pe-ai tăi
    pro |= {f"{p}-{h}" for p, h in product(ELIDE_WHOLE, DEICTIC)}                # de-aia, pe-acolo, pân-acum
    pre = {f"{p}-" for p in PREFIX}
    return pro | pre


PRO_PARTS: frozenset[str] = frozenset(
    {p for u in grammar_units() if not u.startswith("-") and not u.endswith("-") for p in u.split("-")}
    | {"îmi", "îți", "îl", "îi", "își", "mă", "se", "vă", "la", "prin", "din", "alt", "alte", "e"}
)
PREFIX_SET: frozenset[str] = frozenset(PREFIX)
ALL_PARTS = PRO_PARTS | PREFIX_SET
# A diacritic-less spelling is restored only when it is not itself a valid part (ca stays ca).
RESTORE: dict[str, str] = {p.translate(STRIP): p for p in ALL_PARTS
                           if p.translate(STRIP) != p and p.translate(STRIP) not in ALL_PARTS - {"ca"}}
_SEP_CLASS = "".join(re.escape(s) for s in SEPARATORS)
JOINED = re.compile(rf"(?<![\w{_SEP_CLASS}])[^\W\d_]+(?:[{_SEP_CLASS}][^\W\d_]+)+(?![\w{_SEP_CLASS}])")
SPLIT = re.compile(rf"[{_SEP_CLASS}]")
OPENERS = frozenset("([{„\"«'“‘")
UNIT = re.compile(OPEN + r"([^" + OPEN + CLOSE + r"]+)" + CLOSE)
PUA_BASE, PUA_END = 0xF0000, 0xFFFFD
PUA = re.compile("[\U000F0000-\U000FFFFD]")


def unit(content: str) -> str:
    return f"{OPEN}{content}{CLOSE}"


def normalize(text: str) -> str:
    """Same normalization as the roen tokenizer: NFC + cedilla -> comma-below (twice, as there)."""
    for _ in range(2):
        text = unicodedata.normalize("NFC", text).translate(CEDILLA_TO_COMMA)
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
    start: int          # offset of the unit's surface in the text
    end: int
    canonical: str      # "s-a" (proclitic cluster) or "de-" (elision prefix)
    case: str
    nodiac: str
    proclitic: bool     # always True: the spacing rule applies to every unit
    sep: str = HYPHEN   # joining mark as written


def _markers_for(surface: str, canonical: str) -> tuple[str, str] | None:
    case, nod = _case_marker(surface), _diacritic_marker(surface, canonical)
    if case is None or nod is None:
        return None
    return case, nod


def _always(_: str) -> bool:
    return True


def find_clusters(text: str, known: Callable[[str], bool] | None = None) -> list[Match]:
    """Clitic units in normalized text, left to right, non-overlapping.

    known: which canonical units may be used (an inventory); None accepts every well-formed
    candidate (used to count clusters when building an inventory). Per joined word the first
    that applies wins: whole proclitic cluster, then elision prefix.
    """
    ok = known or _always
    found: list[Match] = []
    for m in JOINED.finditer(text):
        surface = m.group(0)
        seps = set(SPLIT.findall(surface))
        if len(seps) != 1:
            continue
        sep = seps.pop()
        parts = SPLIT.split(surface)
        if any(len(a) == 0 for a in parts):
            continue
        # 1. whole proclitic cluster; adjacent repeated parts (la-la-la) are not clitics
        # (as written first: ca-n is "ca în"; restored second: ca-i is "că-i" without diacritics)
        exact = [p.lower() for p in parts]
        exact_ok = all(p in PRO_PARTS for p in exact) and (ok("-".join(exact)) if known else "-".join(exact) in GRAMMAR)
        restored = [RESTORE.get(p, p) for p in exact]
        pro = exact if exact_ok else restored if all(p in PRO_PARTS for p in restored) else None
        if pro is not None and all(a != b for a, b in zip(pro, pro[1:])):
            canonical = "-".join(pro)
            mk = _markers_for(surface.replace(sep, "-"), canonical)
            if mk is not None and ok(canonical):
                found.append(Match(m.start(), m.end(), canonical, *mk, True, sep))
                continue
        if sep in APOSTROPHES:
            continue  # the old apostrophe spelling is recognised for whole proclitic clusters only
        # 2. elision prefix: longest leading run that is a known proclitic unit or a prefix word
        hit = None
        for k in range(len(parts) - 1, 0, -1):
            lead = _canonical_parts(parts[:k], PRO_PARTS | PREFIX_SET)
            rest = parts[k:]
            if lead is None or any(r.lower() == lead[-1] for r in rest):
                continue  # la-la-la is not an elision
            if k == 1 and lead[0] not in PREFIX_SET:
                continue
            first = rest[0][0].lower()
            if first not in (VOWELS if len(lead[-1]) == 1 else ELISION_START):
                continue
            if known is not None and _canonical_parts(rest, PRO_PARTS) is not None and ok("-".join(lead + [
                    p.lower() for p in rest])):
                continue
            if rest[0].lower() in PREFIX_NOT_BEFORE.get(lead[0], ()):
                continue
            canonical = "-".join(lead) + "-"
            if known is None and k > 1 and canonical[:-1] not in GRAMMAR:
                continue
            lead_surface = sep.join(parts[:k]) + sep
            mk = _markers_for(lead_surface.replace(sep, "-"), canonical)
            if mk is not None and ok(canonical):
                hit = Match(m.start(), m.start() + len(lead_surface), canonical, *mk, True, sep)
                break
        if hit is not None:
            found.append(hit)
    return found


def _default_space(prev: str | None) -> bool:
    """Whether a proclitic unit is preceded by a space when no marker says otherwise."""
    return prev is not None and not prev.isspace() and prev not in OPENERS


GRAMMAR: frozenset[str] = frozenset(grammar_units())


def surface_form(canonical: str, case: str, nodiac: str) -> str:
    """The written form of a unit with a case marker and a missing-diacritics marker applied."""
    text = canonical.translate(STRIP) if nodiac else canonical
    return _apply_case(text, case)


def written_forms(canonical: str) -> list[str]:
    """Lower case, capitalised and all-caps forms, each with and without diacritics, in a fixed order."""
    out: list[str] = []
    for nod in ("", MARK_NODIAC):
        for case in ("", MARK_CAP, MARK_UPPER):
            v = surface_form(canonical, case, nod)
            if v not in out:
                out.append(v)
    return out


@dataclass
class Inventory:
    units: list[str]                      # canonical units (detection works on these)
    counts: dict[str, int] = field(default_factory=dict)
    variants: bool = False                # one token per written form instead of markers
    codepoints: bool = False              # units as Private Use Area-A code points, not special tokens
    case_cap: frozenset = frozenset()     # lower-case words that get MARK_WCAP when capitalised after a space
    case_upper: frozenset = frozenset()   # ... MARK_WUPPER when in all caps after a space
    case_cap0: frozenset = frozenset()    # ... MARK_WCAP when capitalised with no space before (text or line start)
    case_upper0: frozenset = frozenset()  # ... MARK_WUPPER when in all caps with no space before

    def __post_init__(self) -> None:
        self._units = frozenset(self.units)
        if len(self._units) != len(self.units):
            raise ValueError("duplicate unit")
        # a written form shared by two units (ca-n, and că-n without diacritics) is one token: the
        # token is the written string, so decoding is the same whichever unit it came from
        forms = [v for u in self.units for v in written_forms(u)] if self.variants else list(self.units)
        self.entities = list(dict.fromkeys(forms))
        self._tokens = frozenset(self.entities)
        self._table = list(MARKERS) + self.entities
        if PUA_BASE + len(self._table) > PUA_END:
            raise ValueError("too many units for the Private Use Area-A")
        self._index = {c: i for i, c in enumerate(self._table)}

    def __contains__(self, canonical: str) -> bool:
        return canonical in self._units

    def has_token(self, content: str) -> bool:
        return content in self._tokens

    def encode_unit(self, content: str) -> str:
        """A unit or marker as it appears in preprocessed text."""
        return chr(PUA_BASE + self._index[content]) if self.codepoints else unit(content)

    def codepoint_chars(self) -> list[str]:
        """Every unit and marker in code-point form, markers first (code-point inventories)."""
        return [chr(PUA_BASE + i) for i in range(len(self._table))]

    def decode_codepoints(self, text: str) -> str:
        """Code-point units back to the delimited form that postprocess() reads."""
        def sub(m: re.Match) -> str:
            i = ord(m.group()) - PUA_BASE
            return unit(self._table[i]) if i < len(self._table) else m.group()
        return PUA.sub(sub, text)

    def special_tokens(self) -> list[str]:
        """Marker units first, then entity units, in a fixed order."""
        return [unit(m) for m in MARKERS] + [unit(e) for e in self.entities]

    def save(self, path: Path) -> None:
        payload = {"format": FORMAT, "markers": list(MARKERS), "variants": self.variants,
                   "codepoints": self.codepoints, "units": self.units, "counts": self.counts,
                   "case_cap": sorted(self.case_cap), "case_upper": sorted(self.case_upper),
                   "case_cap0": sorted(self.case_cap0), "case_upper0": sorted(self.case_upper0)}
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "Inventory":
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("format") != FORMAT or tuple(data.get("markers", ())) != MARKERS:
            raise ValueError(f"unsupported entity inventory: {path}")
        units = data["units"]
        if not isinstance(units, list) or not all(
                isinstance(e, str) and e and OPEN not in e and CLOSE not in e for e in units):
            raise ValueError(f"invalid unit in {path}")
        if not isinstance(data.get("variants"), bool) or not isinstance(data.get("codepoints", False), bool):
            raise ValueError(f"invalid flags in {path}")
        case = {}
        for key in ("case_cap", "case_upper", "case_cap0", "case_upper0"):
            words = data.get(key, [])
            if not isinstance(words, list) or not all(isinstance(w, str) and w and w == w.lower() for w in words):
                raise ValueError(f"invalid {key} in {path}")
            case[key] = frozenset(words)
        return cls(units, data.get("counts", {}), data["variants"], data.get("codepoints", False), **case)

    @classmethod
    def build(cls, texts: Iterable[str], min_count: int = 20, grammar: bool = True,
              variants: bool = True, codepoints: bool = False) -> "Inventory":
        """Grammar units (all of them, whatever their frequency) plus well-formed units seen in the
        texts at least min_count times with an ASCII hyphen. Ordered by frequency, then by name."""
        counts: Counter[str] = Counter()
        for t in texts:
            counts.update(m.canonical for m in find_clusters(normalize(t)) if m.sep == HYPHEN)
        keep = set(GRAMMAR) if grammar else set()
        keep |= {e for e, n in counts.items() if n >= min_count}
        ordered = sorted(keep, key=lambda e: (-counts.get(e, 0), e))
        return cls(ordered, {e: counts.get(e, 0) for e in ordered}, variants, codepoints)


def case_lexicon(texts: Iterable[str], oracle=None, min_lower: int = 20, ratio: float = 2.0) -> dict[str, set]:
    """Words for the word-case markers, as four sets: case_cap / case_upper (capitalised or all-caps
    word after a space) and case_cap0 / case_upper0 (no space before: start of text or line, after a
    bracket or quote). A word qualifies when it is written in lower case at least min_lower times and
    at least ratio times as often as capitalised or in all caps (so names such as România are left
    alone), and, with an oracle tokenizer (the same-data control), only for the contexts where its
    capital or all-caps form costs that tokenizer at least one token more than the mid-sentence form
    " word", so the marker never costs a token there."""
    lower: Counter[str] = Counter()
    cap: Counter[str] = Counter()
    upper: Counter[str] = Counter()
    for t in texts:
        t = normalize(t)
        for m in WORD_RUN.finditer(t):
            w = m.group()
            if len(w) < 2 or (m.start() > 0 and t[m.start() - 1] in JOINERS):
                continue
            low = w.lower()
            if w == low:
                lower[low] += 1
            elif w == _capfirst(low):
                cap[low] += 1
            elif w == low.upper():
                upper[low] += 1
    cands = [w for w, n in lower.items() if n >= min_lower and n >= ratio * (cap[w] + upper[w])]
    out = {"case_cap": {w for w in cands if cap[w]}, "case_upper": {w for w in cands if upper[w]}}
    out["case_cap0"], out["case_upper0"] = set(out["case_cap"]), set(out["case_upper"])
    if oracle is not None:
        def cost(words: list[str], lead: str) -> list[int]:
            return [len(e.ids) for e in oracle.encode_batch([lead + w for w in words], add_special_tokens=False)]
        # the marked form is always the mid-sentence form " word"; unmarked, the word keeps its own lead
        for key, fn, lead in (("case_cap", _capfirst, " "), ("case_upper", str.upper, " "),
                              ("case_cap0", _capfirst, ""), ("case_upper0", str.upper, "")):
            ws = sorted(out[key])
            out[key] = {w for w, a, b in zip(ws, cost([fn(w) for w in ws], lead), cost(ws, " ")) if a >= b + 1}
    return out


class UnsafeInputError(ValueError):
    pass


def preprocess(text: str, inv: Inventory) -> str:
    """Normalized text with clitic units replaced by marker and entity units (lossless)."""
    if OPEN in text or CLOSE in text or PUA.search(text):
        raise UnsafeInputError("input contains reserved private-use characters (U+E000, U+E001 or U+F0000-U+FFFFD)")
    text = normalize(text)
    out: list[str] = []
    pos = 0
    for m in find_clusters(text, inv.__contains__):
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
        out.append(_mark_words(prefix, inv))
        content = m.canonical
        written = surface_form(m.canonical, m.case, m.nodiac)
        if inv.variants and inv.has_token(written):
            content = written
        else:
            if m.case:
                markers.append(m.case)
            if m.nodiac:
                markers.append(m.nodiac)
        if m.sep != HYPHEN:
            markers.append(m.sep)
        out.append("".join(inv.encode_unit(x) for x in markers) + inv.encode_unit(content))
        pos = m.end
    out.append(_mark_words(text[pos:], inv))
    return "".join(out)


def _capfirst(word: str) -> str:
    return word[:1].upper() + word[1:]


def _mark_words(segment: str, inv: Inventory) -> str:
    """Word-case markers on the ordinary words of a text segment (no units inside it)."""
    if not (inv.case_cap or inv.case_upper or inv.case_cap0 or inv.case_upper0):
        return segment
    out: list[str] = []
    pos = 0
    for m in WORD_RUN.finditer(segment):
        s, e, w = m.start(), m.end(), m.group()
        if len(w) < 2 or (s > 0 and segment[s - 1] in JOINERS):
            continue  # second part of a joined word (Cluj-Napoca); the first part (Ajută-ne) is fine
        low = w.lower()
        spaced = s > 0 and segment[s - 1] == " "
        caps, ups = (inv.case_cap, inv.case_upper) if spaced else (inv.case_cap0, inv.case_upper0)
        if low in caps and w == _capfirst(low) and w != low:
            marker = MARK_WCAP if spaced else MARK_WCAP0
        elif low in ups and w == low.upper() and w != low:
            marker = MARK_WUPPER if spaced else MARK_WUPPER0
        else:
            continue
        start = s - 1 if spaced else s
        out.append(segment[pos:start])
        out.append(inv.encode_unit(marker) + " " + low)
        pos = e
    out.append(segment[pos:])
    return "".join(out)


_WORD_MARK_RE = re.compile("(" + "|".join(re.escape(unit(m)) for m in (MARK_WUPPER0, MARK_WCAP0, MARK_WUPPER, MARK_WCAP))
                           + r") ([^\W\d_]+)")
_WORD_MARK_FN = {unit(MARK_WCAP): lambda w: " " + _capfirst(w), unit(MARK_WUPPER): lambda w: " " + w.upper(),
                 unit(MARK_WCAP0): _capfirst, unit(MARK_WUPPER0): str.upper}


def postprocess(text: str, inv: Inventory | None = None) -> str:
    """Inverse of preprocess: units back to surface text (inv is needed for code-point units)."""
    if inv is not None and inv.codepoints:
        text = inv.decode_codepoints(text)
    text = _WORD_MARK_RE.sub(lambda m: _WORD_MARK_FN[m.group(1)](m.group(2)), text)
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
        sep = next((p for p in pending if p in DASH_VARIANTS or p in APOSTROPHES), HYPHEN)
        if sep != HYPHEN:
            surface = surface.replace(HYPHEN, sep)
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
        if inventory.codepoints:
            for c in inventory.codepoint_chars():
                if len(tokenizer.encode(c, add_special_tokens=False).ids) != 1:
                    raise ValueError(f"unit U+{ord(c):05X} is not a single token")
        else:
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
        return postprocess(self.tok.decode(ids, skip_special_tokens=False), self.inv)
