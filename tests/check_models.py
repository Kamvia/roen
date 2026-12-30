# File: tests/check_models.py
"""Invariant checks for every trained model under models/.

    python -I tests/check_models.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "roen_tokenizer"))
from build import special_tokens  # noqa: E402
from clitics import EntityTokenizer, normalize, unit  # noqa: E402
import unicodedata  # noqa: E402

ENTITY_SAMPLES = [
    "S-a dus. L-am văzut ieri, într-o zi; nu mi-a spus nimic.",
    "SPUNE-MI tot! (s-au dus)  si-a luat  sa-l vada,\n„N-am timp”",
    "Ștefan cel Mare s-a dus într-un an; dându-i-le și spunându-mi-o.",
]

SAMPLES = [
    "Ștefan cel Mare și Sfânt a domnit în Moldova între 1457 și 1504.",
    "ȘTEFAN CEL MARE, ȚARA ROMÂNEASCĂ, ĂSTA, ÂNCĂ",
    "s-a dus într-o zi să-și ia n-am ce-ți face dintr-un an",
    "Art. 1" + " " * 24 + "Anexa nr. 2\n\n\tTabelul 3\t\t12.345,67 lei",
    "The quick brown fox doesn't jump; it's 2026-12-29.",
    "def get_user_name(user_id: int) -> str:\n    return users[user_id]['name']  # getUserName",
    "Emoji \U0001F600, CJK 漢字, Greek λόγος, Cyrillic слово, math ∑ x² ≤ 10⁻³.",
]


def check(model_dir: Path) -> list[str]:
    errors = []
    tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    manifest = json.loads((model_dir / "manifest.json").read_text(encoding="utf-8"))
    if tok.get_vocab_size() != manifest["vocab_size"]:
        errors.append(f"vocab {tok.get_vocab_size()} != manifest {manifest['vocab_size']}")
    for i, t in enumerate(special_tokens()):
        if tok.token_to_id(t) != i:
            errors.append(f"special {t} id {tok.token_to_id(t)} != {i}")
    normalizer = manifest.get("normalizer", "ro")
    expect = {"ro": normalize, "nfc": lambda t: unicodedata.normalize("NFC", t)}.get(normalizer, lambda t: t)
    for s in SAMPLES:
        if tok.decode(tok.encode(s, add_special_tokens=False).ids) != expect(s):
            errors.append(f"round-trip failed: {s!r}")
    comma = "Și țara, ȘTEFAN, ȚARA"
    ced = "Şi ţara, ŞTEFAN, ŢARA"
    combining = "S\u0326i t\u0326ara, S\u0327TEFAN, T\u0327ARA"
    if normalizer == "ro":
        if tok.decode(tok.encode(comma, add_special_tokens=False).ids) != ced:
            errors.append("comma-below input not mapped to cedilla")
        ref = tok.encode(ced, add_special_tokens=False).ids
        for variant in (comma, combining):
            if tok.encode(variant, add_special_tokens=False).ids != ref:
                errors.append(f"{variant!r} gives different IDs from the cedilla form")
    if normalizer == "none":
        for raw in (comma, ced, "Densuşianu, Türkçe şehir", "Cafe\u0301 vs Caf\u00e9 (NFD vs NFC)"):
            if tok.decode(tok.encode(raw, add_special_tokens=False).ids) != raw:
                errors.append(f"byte-exact round-trip failed: {raw!r}")
    digits = tok.encode("1234567", add_special_tokens=False).tokens
    if manifest.get("model") == "sentencepiece-unigram" and digits[:1] == ["\u2581"]:
        digits = digits[1:]  # SentencePiece word-start marker, not part of the number
    expected = ["123", "456", "7"] if manifest.get("pattern") == "o200k-d3" else list("1234567")
    if digits != expected:
        errors.append(f"digit split {digits}, expected {expected}")
    run = tok.encode("a" + " " * 16 + "b", add_special_tokens=False).ids
    if len(run) > 4:
        errors.append(f"16-space run costs {len(run)} tokens")
    if (model_dir / "entities.json").is_file():
        etok = EntityTokenizer.from_dir(model_dir)
        for k, t in enumerate(etok.inv.special_tokens()):
            if tok.token_to_id(t) != len(special_tokens()) + k:
                errors.append(f"entity unit {t!r} id {tok.token_to_id(t)} != {len(special_tokens()) + k}")
        for s in SAMPLES + ENTITY_SAMPLES:
            if etok.decode(etok.encode(s)) != normalize(s):
                errors.append(f"entity round-trip failed: {s!r}")
        if tok.token_to_id(unit("s-a")) not in etok.encode("Ieri s-a dus."):
            errors.append("s-a is not encoded as one entity")
    for name in ("tokenizer_config.json", "special_tokens_map.json"):
        if not (model_dir / name).is_file():
            errors.append(f"missing {name}")
    return errors


def main() -> int:
    dirs = sorted(p for p in (ROOT / "models").iterdir() if (p / "tokenizer.json").is_file())
    failed = 0
    for d in dirs:
        errs = check(d)
        print(f"{d.name}: {'ok' if not errs else 'FAIL'}")
        for e in errs:
            print(f"  - {e}")
        failed += bool(errs)
    if not dirs:
        print("no models found")
        return 1
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
