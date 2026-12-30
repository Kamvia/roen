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
    MARK_CAP,
    MARK_NODIAC,
    MARK_UPPER,
    OPEN,
    Inventory,
    UnsafeInputError,
    find_clusters,
    normalize,
    postprocess,
    preprocess,
    unit,
)

INV = Inventory(["s-a", "l-am", "într-o", "într-un", "mi-a", "să-l", "şi-a", "n-am", "-mi", "-le", "-i-le"])


class TestDetection(unittest.TestCase):
    def canon(self, text: str) -> list[str]:
        return [m.canonical for m in find_clusters(normalize(text))]

    def test_proclitic_clusters(self) -> None:
        self.assertEqual(self.canon("Ieri s-a dus și l-am văzut într-o zi."), ["s-a", "l-am", "într-o"])

    def test_enclitic_tail_keeps_host(self) -> None:
        self.assertEqual(self.canon("spune-mi"), ["-mi"])
        self.assertEqual(self.canon("dându-i-le"), ["-i-le"])

    def test_not_clitics(self) -> None:
        for text in ("a II-a", "nord-est", "Ana-Maria", "Cluj-Napoca", "e-mail", "text-align", "ex-articolul"):
            self.assertEqual(self.canon(text), [], text)

    def test_case_and_diacritics(self) -> None:
        ms = find_clusters(normalize("S-a SPUNE-MI si-a"))
        self.assertEqual([(m.canonical, m.case, m.nodiac) for m in ms],
                         [("s-a", MARK_CAP, ""), ("-mi", MARK_UPPER, ""), ("şi-a", "", MARK_NODIAC)])

    def test_mixed_case_is_left_alone(self) -> None:
        self.assertEqual(self.canon("s-A"), [])


class TestRoundTrip(unittest.TestCase):
    CASES = [
        "S-a dus.", "s-a dus", "(s-a dus)", "\nS-A DUS", "Ieri  s-a dus", " s-a", "s-a", "x\ts-a",
        "„L-am văzut”", "SPUNE-MI", "spune-mi-le", "dându-i-le", "si-a luat", "Sa-l vad", "Şi-a luat ţara", "Și-a luat țara",
        "n-am, n-am!", "într-un an într-o zi", "Jean-Le", "", "fără clitice aici",
    ]

    def test_lossless_after_normalization(self) -> None:
        for text in self.CASES:
            self.assertEqual(postprocess(preprocess(text, INV)), normalize(text), repr(text))

    def test_entity_is_invariant(self) -> None:
        ent = unit("s-a")
        for text in ("Ieri s-a dus", "S-a dus", "S-A DUS", "(s-a dus)"):
            self.assertIn(ent, preprocess(text, INV), text)
        self.assertIn(unit("şi-a"), preprocess("si-a luat", INV))

    def test_unknown_cluster_stays_text(self) -> None:
        self.assertEqual(preprocess("le-ar fi", INV), "le-ar fi")

    def test_reserved_characters_rejected(self) -> None:
        for bad in (OPEN, CLOSE, f"x{OPEN}s-a{CLOSE}"):
            with self.assertRaises(UnsafeInputError):
                preprocess(bad, INV)


class TestInventory(unittest.TestCase):
    def test_build_thresholds(self) -> None:
        inv = Inventory.build(["s-a s-a s-a l-am", "s-a l-am într-o"], min_count=2, max_entities=10)
        self.assertEqual(inv.entities, ["s-a", "l-am"])
        self.assertEqual(inv.counts, {"s-a": 4, "l-am": 2})

    def test_special_token_order(self) -> None:
        toks = INV.special_tokens()
        self.assertEqual(len(toks), 5 + len(INV.entities))
        self.assertTrue(all(t.startswith(OPEN) and t.endswith(CLOSE) for t in toks))


if __name__ == "__main__":
    unittest.main()
