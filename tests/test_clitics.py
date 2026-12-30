# File: tests/test_clitics.py
"""Unit tests for Romanian clitic entities (detection and lossless pre/post-processing).

    python -I tests/test_clitics.py
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "roen_tokenizer"))
from clitics import (  # noqa: E402
    CLOSE,
    GRAMMAR,
    MARK_CAP,
    MARK_NODIAC,
    MARK_UPPER,
    MARKERS,
    OPEN,
    Inventory,
    UnsafeInputError,
    find_clusters,
    normalize,
    postprocess,
    preprocess,
    unit,
)

INV = Inventory(sorted(GRAMMAR))


class TestDetection(unittest.TestCase):
    def canon(self, text: str) -> list[str]:
        return [m.canonical for m in find_clusters(normalize(text), INV.__contains__)]

    def test_proclitic_clusters(self) -> None:
        self.assertEqual(self.canon("Ieri s-a dus și l-am văzut într-o zi."), ["s-a", "l-am", "într-o"])

    def test_enclitic_tail_keeps_host(self) -> None:
        self.assertEqual(self.canon("spune-mi"), ["-mi"])
        self.assertEqual(self.canon("dându-i-le"), ["-i-le"])

    def test_not_clitics(self) -> None:
        for text in ("a II-a", "nord-est", "Ana-Maria", "Cluj-Napoca", "e-mail", "text-align", "ex-articolul",
                     "la-la-la", "n-gram", "p-value", "D-Day", "d-l Popescu", "de-escalate", "I-beam", "don't", "I'm"):
            self.assertEqual(self.canon(text), [], text)

    def test_rare_clusters_are_units(self) -> None:
        for text, want in (("ți-le", "ți-le"), ("dându-i-le", "-i-le"), ("dați-mi-le", "-mi-le"),
                           ("văzutu-l-am", "-l-am"), ("fost-a", "-a"), ("duce-m-aș", "-m-aș"), ("să-mi-l", "să-mi-l")):
            self.assertEqual(self.canon(text), [want], text)

    def test_elision_prefixes(self) -> None:
        for text, want in (("de-aia", "de-"), ("pe-acolo", "pe-"), ("n-are", "n-"), ("la-nceput", "la-"),
                           ("într-însul", "într-"), ("ca-n", "ca-n"), ("mi-aduc", "mi-")):
            self.assertEqual(self.canon(text), [want], text)

    def test_ca_versus_ca_breve(self) -> None:
        ms = find_clusters(normalize("ca-n poveste, ca-i frig"), INV.__contains__)
        self.assertEqual([(m.canonical, m.nodiac) for m in ms], [("ca-n", ""), ("că-i", MARK_NODIAC)])

    def test_separator_variants(self) -> None:
        for text in ("s\u2013a", "s\u2011a", "s\u2010a", "s'a", "s\u2019a"):
            ms = find_clusters(normalize(text), INV.__contains__)
            self.assertEqual([m.canonical for m in ms], ["s-a"], text)
        self.assertEqual(self.canon("dă\u2013mi"), ["-mi"])
        self.assertEqual(self.canon("dă'mi"), [])  # apostrophe: whole proclitic clusters only

    def test_case_and_diacritics(self) -> None:
        ms = find_clusters(normalize("S-a SPUNE-MI si-a"))
        self.assertEqual([(m.canonical, m.case, m.nodiac) for m in ms],
                         [("s-a", MARK_CAP, ""), ("-mi", MARK_UPPER, ""), ("și-a", "", MARK_NODIAC)])

    def test_mixed_case_is_left_alone(self) -> None:
        self.assertEqual(self.canon("s-A"), [])


class TestRoundTrip(unittest.TestCase):
    CASES = [
        "S-a dus.", "s-a dus", "(s-a dus)", "\nS-A DUS", "Ieri  s-a dus", " s-a", "s-a", "x\ts-a",
        "„L-am văzut”", "SPUNE-MI", "spune-mi-le", "dându-i-le", "si-a luat", "Sa-l vad", "Şi-a luat ţara",
        "n-am, n-am!", "într-un an într-o zi", "Jean-Le", "", "fără clitice aici",
        "S\u2013a dus", "Ieri s\u2011a dus", "S'a dus într'o zi", "DE-AIA", "N-are rost", "la-nceput", "(de-aia)",
        "Dusu-s-a", "Văzutu-l-am", "dați-mi-le", "Ți-le dau", "x,s-a", "ca-n povești", "Mi-aduc aminte",
    ]

    def test_lossless_after_normalization(self) -> None:
        for text in self.CASES:
            self.assertEqual(postprocess(preprocess(text, INV)), normalize(text), repr(text))

    def test_entity_is_invariant(self) -> None:
        ent = unit("s-a")
        for text in ("Ieri s-a dus", "S-a dus", "S-A DUS", "(s-a dus)"):
            self.assertIn(ent, preprocess(text, INV), text)
        self.assertIn(unit("și-a"), preprocess("si-a luat", INV))

    def test_unknown_cluster_stays_text(self) -> None:
        small = Inventory(["s-a"])
        self.assertEqual(preprocess("le-ar fi", small), "le-ar fi")

    def test_reserved_characters_rejected(self) -> None:
        for bad in (OPEN, CLOSE, f"x{OPEN}s-a{CLOSE}"):
            with self.assertRaises(UnsafeInputError):
                preprocess(bad, INV)


class TestInventory(unittest.TestCase):
    def test_build_observed_only(self) -> None:
        inv = Inventory.build(["s-a s-a s-a l-am", "s-a l-am într-o"], min_count=2, grammar=False)
        self.assertEqual(inv.entities, ["s-a", "l-am"])
        self.assertEqual(inv.counts, {"s-a": 4, "l-am": 2})

    def test_build_keeps_every_grammar_unit(self) -> None:
        inv = Inventory.build(["s-a s-a", "x-y-z"], min_count=2)
        self.assertEqual(set(inv.entities), set(GRAMMAR))
        self.assertEqual(inv.entities[0], "s-a")
        self.assertEqual(inv.counts["ți-le"], 0)

    def test_special_token_order(self) -> None:
        toks = INV.special_tokens()
        self.assertEqual(len(toks), len(MARKERS) + len(INV.entities))
        self.assertTrue(all(t.startswith(OPEN) and t.endswith(CLOSE) for t in toks))


if __name__ == "__main__":
    unittest.main()
