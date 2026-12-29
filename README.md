# roen

**Byte-level BPE tokenizers for Romanian and English**, with optional code and maths, trained on CPU from a configurable data mix.

On Romanian, roen matches or beats the best published Romanian tokenizers at the same vocabulary size. It uses 23% fewer tokens than GPT-OSS and 32% fewer than Llama 3, and stays within 3% of them on English (2.7% behind GPT-OSS, 1.6% behind Llama 3).

| | |
|---|---|
| **Romanian** | 1.584 tokens/word (`roen-code-math-128k`), vs 2.063 for GPT-OSS and 2.337 for Llama 3 |
| **English** | 1.309 tokens/word, vs 1.275 for GPT-OSS and 1.288 for Llama 3 |
| **Lossless** | byte-level: every string round-trips after NFC and the cedilla mapping; each Romanian capital (`Ș Ț Ă Â Î`) is a single token |
| **Old-style diacritics** | `ş ţ Ş Ţ` (cedilla) map to `ș ț Ș Ț` (comma-below) inside the tokenizer |
| **LLM-ready** | 128 special tokens pinned to IDs 0–127: ChatML, tools, reasoning, FIM, vision, reserved |
| **Training** | one TOML mix file, any number of sources; about 5 minutes per model on CPU |

---

## Models

| Model | Vocab | Training mix | Use it for |
|---|---:|---|---|
| [`roen-code-math-128k`](models/roen-code-math-128k) | 128,000 | ro 60% / en 25% / code 10% / maths 5% | **Recommended** for LLMs |
| [`roen-code-math-96k`](models/roen-code-math-96k) | 96,000 | ro 60% / en 25% / code 10% / maths 5% | Smaller models that see code |
| [`roen-128k`](models/roen-128k) | 128,000 | ro 70% / en 30% | Text-only models |
| [`roen-96k`](models/roen-96k) | 96,000 | ro 70% / en 30% | Text-only, smaller embedding |
| [`roen-64k`](models/roen-64k) | 64,000 | ro 70% / en 30% | Small models (embedding-bound) |

Each model folder contains `tokenizer.json`, `tokenizer_config.json`, `special_tokens_map.json`, the `mix.toml` it was trained on, and a `manifest.json` with the actual per-source shares.

## Quick start

```bash
pip install -r requirements.txt
```

With `tokenizers`:

```python
from tokenizers import Tokenizer

tok = Tokenizer.from_file("models/roen-code-math-128k/tokenizer.json")
enc = tok.encode("Ştefan cel Mare s-a dus într-o zi la Suceava.", add_special_tokens=False)
print(enc.tokens)
print(tok.decode(enc.ids))   # "Ștefan cel Mare s-a dus într-o zi la Suceava." (cedilla mapped)
```

With `transformers`:

```python
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("models/roen-code-math-128k")
ids = tok.apply_chat_template(
    [{"role": "user", "content": "Salut, ce faci?"}], add_generation_prompt=True
)
print(tok.decode(ids))
# <|im_start|>user
# Salut, ce faci?<|im_end|>
# <|im_start|>assistant
```

BOS is not added automatically (`add_bos_token: false`). Add `<|begin_of_text|>` (ID 0) yourself if your model needs it.

> **Untrusted input:** like all Hugging Face tokenizers, raw text containing `<|im_start|>` is encoded as the real special token. For untrusted input, encode with `split_special_tokens=True` in `transformers`.

## Benchmark

Romanian: rai's public curated held-out set (Wikipedia, Wikisource legislation, books: 3,126 documents, 11.1M characters). English: 10M characters of FineWeb-Edu, disjoint from training. Code and maths: 5M-character held-out slices of codeparrot-clean and FineMath. The wiki, legal, code and maths columns are **characters per token** (higher is better); tok/word is lower is better.

| Tokenizer | Vocab | ro tok/word | wiki | legal | en tok/word | code | maths |
|---|---:|---:|---:|---:|---:|---:|---:|
| **roen-code-math-128k** | 128k | **1.584** | 3.95 | **4.92** | 1.309 | 3.98 | 3.43 |
| rai 128k-ro70 | 128k | 1.589 | 3.94 | 4.89 | – | – | – |
| **roen-128k** | 128k | 1.589 | 3.96 | 4.85 | 1.306 | 3.12 | 3.19 |
| **roen-code-math-96k** | 96k | 1.619 | 3.85 | 4.83 | 1.333 | 3.91 | 3.39 |
| rai 96k-ro70 | 96k | 1.624 | 3.85 | 4.80 | – | – | – |
| **roen-96k** | 96k | 1.624 | 3.86 | 4.76 | 1.329 | 3.01 | 3.13 |
| **roen-64k** | 64k | 1.687 | 3.71 | 4.57 | 1.370 | 2.87 | 3.05 |
| Salamandra | 256k | 1.856 | 3.44 | 4.19 | 1.436 | 3.29 | 3.12 |
| OpenEuroLLM v2 | 262k | 1.937 | 3.36 | 3.88 | 1.300 | 3.41 | 3.32 |
| Neurograf | 80k | 1.952 | 3.90 | 2.93 | 1.642 | 1.99 | 2.83 |
| GPT-OSS | 200k | 2.063 | 3.20 | 3.63 | 1.275 | 4.11 | 3.63 |
| Qwen3.5 | 248k | 2.123 | 3.06 | 3.55 | 1.333 | 3.84 | 3.32 |
| Llama 3 | 128k | 2.337 | 2.86 | 3.20 | 1.288 | 4.15 | 3.61 |

rai rows come from rai's published gate report, where English, code and maths were measured on different sets, so those cells are blank. Every measured tokenizer decodes every checked document back exactly. The full table (20+ tokenizers, books domain, probe sentences) is in [`reports/bench.txt`](reports/bench.txt) and [`reports/bench.json`](reports/bench.json).

**Notes**
- Neurograf, trained on Romanian only, is the strongest at its size on Romanian prose (wiki 3.90). Its legal score drops because it has no whitespace-run tokens and the legal annexes are space-aligned tables.
- The code held-out set comes from the same source as the code training data (disjoint documents), so code numbers are probably slightly optimistic compared with code in general.

## Design

Each choice fixes a weakness measured in other tokenizers:

| Choice | Why |
|---|---|
| Byte-level BPE, no character-coverage cut-off | SentencePiece with `character_coverage=0.9995` can drop rare capitals (`Ș Ț Ă Â`) to byte fallback |
| NFC + cedilla → comma-below inside the tokenizer | Old-style `ş ţ` input is common; mapping only in the data pipeline leaves it fragmented at inference |
| Case-aware pre-tokenizer (GPT-OSS `o200k` style) | Clean splits for ALL-CAPS text, CamelCase identifiers and English contractions |
| One punctuation mark may attach to letters | Romanian clitics (`-a`, `-o`, `-și`, `-un`) become tokens instead of three pieces |
| One digit per token | Consistent number handling for arithmetic |
| Synthetic layout text (space runs 2–32, tabs, newline runs) | Web corpora collapse whitespace; without this, aligned tables cost one token per space |
| Romanian-heavy, multi-domain mix | Equal sampling across many languages leaves Romanian too few vocabulary slots |

## Training your own

### 1. Data

```bash
# Romanian web text (FineWeb-2), normalized, with rai held-out overlap removed (13-word shingles)
python -I data_prep/fetch_ro.py --chars 400000000 --out data/fw2_ro.jsonl
python -I data_prep/prep_ro.py --rai /path/to/rai --src data/fw2_ro.jsonl --out data/ro_train.jsonl

# English (FineWeb-Edu): held-out first, training from later row groups
python -I data_prep/fetch_en.py --chars 10000000 --out data/en_heldout.jsonl
python -I data_prep/fetch_en.py --skip-chars 61000000 --chars 190000000 --out data/en_train.jsonl

# Any other Hugging Face dataset (parquet, .jsonl, .jsonl.gz, .json.gz)
python -I data_prep/fetch_hf.py --shard datasets/HuggingFaceTB/finemath/finemath-4plus/train-00000-of-00064.parquet \
    --column text --skip-chars 6000000 --chars 30000000 --out data/math_train.jsonl
python -I data_prep/fetch_hf.py --shard datasets/codeparrot/codeparrot-clean/file-000000000001.json.gz \
    --column content --skip-chars 6000000 --chars 60000000 --out data/code_train.jsonl
```

All data files are JSONL with a `text` field. Downloads retry on rate limits.

### 2. Mix

A mix file lists the sources and their shares:

```toml
[mix]
max_chars = 560_000_000
layout_docs = 20000
on_exhausted = "stop"          # or "redistribute"

[[source]]
name = "ro-web"
path = "data/ro_train.jsonl"
share = 0.6
layout = true                  # leftover documents may feed the layout snippets

[[source]]
name = "code"
path = "data/code_train.jsonl"
share = 0.1
```

Shares must sum to 1. Documents are interleaved so the running mix always matches the targets. Ready-made mixes are in [`mixes/`](mixes).

### 3. Train and check

```bash
python -I roen_tokenizer/train.py --mix mixes/ro-en-code-math.toml --vocab-size 128000 --out models/my-128k
python -I tests/check_models.py
```

Run from the repository root so relative data paths in mix files resolve. `check_models.py` verifies, for every model, the special-token IDs, exact round-trip (Romanian, English, code, tables, emoji, CJK), cedilla mapping, one-digit splitting and whitespace-run cost.

### 4. Benchmark

```bash
python -I data_prep/fetch_baselines.py --out data/baselines
python -I roen_tokenizer/bench.py --rai /path/to/rai --en data/en_heldout.jsonl \
    --extra code=data/code_heldout.jsonl --extra math=data/math_heldout.jsonl \
    --json reports/bench.json \
    mine=models/my-128k/tokenizer.json gpt-oss=data/baselines/gpt-oss.json
```

`fetch_baselines.py` downloads the public comparison tokenizers from their official, ungated repositories.

## Repository layout

```
roen_tokenizer/
  build.py           normalizer, pre-tokenizer patterns, special tokens, transformers config
  mix.py             mix-file loading, validation and interleaving
  train.py           training from a mix file
  bench.py           benchmark
data_prep/
  hf_stream.py       streaming Hugging Face reader with retries
  fetch_ro.py        FineWeb-2 Romanian
  fetch_en.py        FineWeb-Edu English (held-out and training)
  fetch_hf.py        any Hugging Face dataset
  prep_ro.py         normalization and held-out overlap removal
  fetch_baselines.py comparison tokenizers
mixes/               training-mix files
models/              trained tokenizers
reports/             benchmark results
tests/               model checks
```

## Limitations

- **Sample size:** models are trained on 0.56B characters. A larger sample mostly helps rare words; expect gains of about 1%, not a different ranking.
- **Single sources per domain:** Romanian comes from web text only (FineWeb-2). Adding books, news and conversational Romanian is the most useful next step.
- **Romanian evaluation:** the held-out set covers Wikipedia, legislation and books. There is no public Romanian web or conversational held-out set in the benchmark.

## License

Code and trained tokenizers are released under the [MIT License](LICENSE). The benchmark uses rai's held-out set (CC BY-SA 4.0), which is not included in this repository.

## Acknowledgements

- Romanian held-out evaluation set from [rai](https://github.com/pax-k/rai) (`eval/tokenizer/`, CC BY-SA 4.0; derived from Romanian Wikipedia and Wikisource).
- Training data: [FineWeb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2), [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu), [FineMath](https://huggingface.co/datasets/HuggingFaceTB/finemath) and [codeparrot-clean](https://huggingface.co/datasets/codeparrot/codeparrot-clean). Check each dataset's licence before redistributing derived data.
- Built with Hugging Face [`tokenizers`](https://github.com/huggingface/tokenizers).
