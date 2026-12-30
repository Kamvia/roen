# roen

**Byte-level BPE tokenizers for Romanian + English and for English**, with optional code and maths, trained on CPU from a configurable data mix.

On Romanian, roen matches or beats the best published Romanian tokenizers at the same vocabulary size. It uses 23% fewer tokens than GPT-OSS and 32% fewer than Llama 3, and stays within 3% of them on English (2.7% behind GPT-OSS, 1.6% behind Llama 3).

| | |
|---|---|
| **Romanian** | 1.584 tokens/word (`roen-code-math-128k`), vs 2.063 for GPT-OSS and 2.337 for Llama 3 |
| **English** | 1.309 tokens/word, vs 1.275 for GPT-OSS and 1.288 for Llama 3 |
| **Lossless** | byte-level: every string round-trips after NFC and the ș/ț → ş/ţ mapping; each Romanian capital (`Ş Ţ Ă Â Î`) is a single token |
| **One form for ş/ș and ţ/ț** | `ș ț Ș Ț` (comma-below) and the combining sequences map to `ş ţ Ş Ţ` (cedilla, 65% of the S/T diacritics in Romanian web text) inside the tokenizer |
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

English-only models (web 40% / educational 20% / Wikipedia 12% / books 8% / code 12% / maths 8%, no normalization, byte-exact round-trip):

| Model | Vocab | Numbers | Use it for |
|---|---:|---|---|
| [`en-sb-200k`](models/en-sb-200k) | 199,999 | groups of up to 3 digits | Multi-word tokens (SuperBPE-style): 18% fewer tokens than `en-200k` |
| [`en-200k`](models/en-200k) | 200,000 | groups of up to 3 digits | Best compression among single-word tokenizers |
| [`en-128k`](models/en-128k) | 128,000 | groups of up to 3 digits | **Recommended** English tokenizer |
| [`en-128k-d1`](models/en-128k-d1) | 128,000 | one digit per token | Models that need regular arithmetic |

Unigram experiment (ro 70% / en 30%, an 80M-character slice of the `roen-*` mix, [`mixes/ro-en-80m.toml`](mixes/ro-en-80m.toml)); not recommended, kept to compare algorithms on identical data:

| Model | Algorithm | Vocab sizes | Trainer |
|---|---|---|---|
| `roen-spm-{64k,96k,128k}` | SentencePiece Unigram (character-level, byte fallback) | 64k / 96k / 128k | `roen_tokenizer/train_spm.py` |
| `roen-uni-{64k,96k,128k}` | Byte-level Unigram (same pre-tokenizer as `roen-*`) | 64k / 96k / 128k | `roen_tokenizer/train.py --model unigram` |
| `roen-bpe80m-{64k,96k,128k}` | Byte-level BPE, same 80M slice (control) | 64k / 96k / 128k | `roen_tokenizer/train.py` |

On rai's curated Romanian held-out set, SentencePiece Unigram uses about 6% more tokens per word than BPE trained on the same data, and byte-level Unigram about 17% more.

Romanian SuperBPE (experimental): `roen-sb-128k` is a 112k `roen` stage-1 BPE on the `ro-en` mix plus 16k cross-word merges learned with `roen_tokenizer/superbpe.py` on 150M characters of the same mix (`--extra 16000 --max-words 6`). Frequent phrases and clitic clusters become single tokens (`S-a`, `L-am`, ` într-o zi`, ` la Bucureşti`, ` conformitate cu`); digits, newlines and whitespace runs tokenize as in stage 1.

Clitic entities (experimental): `roen-ent-{64k,128k}` are the `roen-bpe80m-*` setup with Romanian clitic clusters (`s-a`, `l-am`, `într-o`, `spune-mi`) replaced before tokenization by one invariant unit each, plus marker units for capitals, missing diacritics and spacing, so `S-a`, `s-a` and `si-a` share one entity and text round-trips exactly. Use them through the wrapper, not the bare `tokenizer.json`:

```python
from pathlib import Path
from roen_tokenizer.clitics import EntityTokenizer
tok = EntityTokenizer.from_dir(Path("models/roen-ent-64k"))
ids = tok.encode("S-a dus și l-am văzut.")
tok.decode(ids)
```

Inventory: `roen_tokenizer/build_entities.py` (250 entities from the 80M slice); training: `train.py --entities`. On rai's curated held-out set they use 0.4% fewer tokens than `roen-bpe80m-*` overall and 1.2% fewer on sentences with clitics; whether models learn better from them is what the proxy ablation in rai-lab tests.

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
print(tok.decode(enc.ids))   # "Ştefan cel Mare s-a dus într-o zi la Suceava." (one form: cedilla)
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

## English benchmark

Seven held-out sets, 5–10M characters each, none used in training: FineWeb (web), FineWeb-Edu, English Wikipedia, PG-19 books, UltraChat prompts, Python (codeparrot-clean) and maths (FineMath). Characters per token, higher is better; geomean is the geometric mean across sets. Bold marks the best value in each group: multi-word tokenizers (first two rows) and single-word tokenizers (the rest).

| Tokenizer | Vocab | web | edu | wiki | books | chat | code | maths | geomean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **en-sb-200k** (multi-word) | 200k | 5.96 | 6.26 | 6.03 | 5.39 | 6.55 | **4.68** | **4.49** | **5.570** |
| SuperBPE (research, multi-word) | 200k | **6.16** | **6.43** | **6.07** | **5.51** | **6.70** | 4.09 | 4.39 | 5.533 |
| **en-200k** | 200k | **4.76** | **4.95** | **4.88** | **4.36** | **5.12** | **4.21** | **3.78** | **4.558** |
| **en-128k** | 128k | 4.70 | 4.89 | 4.80 | 4.30 | 5.07 | 4.14 | 3.75 | 4.499 |
| MiniMax-M2 | 200k | 4.64 | 4.83 | 4.69 | 4.19 | 5.02 | 4.04 | 3.70 | 4.423 |
| **en-128k-d1** | 128k | 4.59 | 4.77 | 4.61 | 4.27 | 5.00 | 4.08 | 3.50 | 4.377 |
| GPT-OSS (`o200k`) | 200k | 4.60 | 4.75 | 4.59 | 4.12 | 4.98 | 4.11 | 3.63 | 4.375 |
| Llama 3 | 128k | 4.55 | 4.70 | 4.54 | 4.07 | 4.93 | 4.15 | 3.61 | 4.343 |
| `cl100k` (OLMo 2, Phi-4) | 100k | 4.55 | 4.70 | 4.53 | 4.07 | 4.93 | 4.15 | 3.59 | 4.339 |
| DeepSeek-V3 | 129k | 4.52 | 4.74 | 4.61 | 4.09 | 4.92 | 3.84 | 3.67 | 4.317 |
| Qwen3 | 152k | 4.45 | 4.59 | 4.37 | 4.05 | 4.86 | 4.09 | 3.37 | 4.227 |
| Mistral Tekken | 131k | 4.37 | 4.56 | 4.37 | 4.01 | 4.77 | 3.83 | 3.37 | 4.159 |
| GPT-2 | 50k | 4.40 | 4.61 | 4.48 | 3.83 | 4.78 | 2.25 | 3.35 | 3.850 |

- `en-200k` uses 4.0% fewer tokens than GPT-OSS at the same vocabulary size, and 3.0% fewer than MiniMax-M2. `en-128k` beats GPT-OSS with 64% of its vocabulary, and uses 3.5% fewer tokens than Llama 3 at the same size.
- Six of the seven test sets come from the same sources as training data (disjoint documents, articles and books), which favours roen. Chat prompts are the one source not in training, and there `en-128k` still uses 1.9% fewer tokens than GPT-OSS.
- Grouping digits in threes accounts for about 3% of the gain over `en-128k-d1`.
- Multi-word tokenizers are a different kind: one token can span several words (`ĠinĠtheĠmorning`, `ĠUnitedĠStates`). `en-sb-200k` uses 18% fewer tokens than `en-200k` and 21% fewer than GPT-OSS. Against the published SuperBPE tokenizer it is ahead overall (geomean 5.570 vs 5.533), with 14.6% more characters per token on code and 2.3% more on maths, and 1–3% fewer on prose. Its code lead benefits from code training data drawn from the same source as the code test set.
- Code is Python only. Every tokenizer round-trips every checked document exactly.

Full results: [`reports/bench_en.txt`](reports/bench_en.txt), [`reports/bench_en.json`](reports/bench_en.json).

## Design

Each choice fixes a weakness measured in other tokenizers:

| Choice | Why |
|---|---|
| Byte-level BPE, no character-coverage cut-off | SentencePiece with `character_coverage=0.9995` can drop rare capitals (`Ș Ț Ă Â`) to byte fallback |
| NFC + comma-below → cedilla inside the tokenizer (`roen-*` only) | Romanian text mixes `ş ţ` and `ș ț`; mapping only in the data pipeline leaves it fragmented at inference. The cedilla is the more frequent form (65%). English models use no normalization (`--normalizer none`), since the mapping would also change Turkish `ş` |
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
python -I roen_tokenizer/train.py --mix mixes/en.toml --vocab-size 128000 --pattern o200k-d3 --normalizer none --out models/my-en-128k
python -I tests/check_models.py
```

Multi-word (SuperBPE-style) tokenizer: train stage 1 at 180k, then add 20k merges learned across word boundaries:

```bash
python -I roen_tokenizer/train.py --mix mixes/en.toml --vocab-size 180000 --pattern o200k-d3 --normalizer none --out models/stage1-180k
python -I roen_tokenizer/superbpe.py --stage1 models/stage1-180k --mix mixes/en.toml --chars 150000000 \
    --extra 20000 --max-words 6 --out models/en-sb-200k
```

Stage 2 keeps numbers, newlines and whitespace runs out of multi-word tokens, so they tokenize exactly as in stage 1, and caps each new token at `--max-words` stage-1 tokens. It needs about 5 GB of memory per 30M stage-1 tokens of phrases (about 150M characters).

`--pattern` selects number splitting (`o200k`: one digit per token; `o200k-d3`: groups of up to three). `--normalizer` is `ro` (NFC + comma-below → cedilla), `nfc` or `none`.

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

For any other set of held-out files, `bench_sets.py` reports characters per token per set and the geometric mean:

```bash
python -I roen_tokenizer/bench_sets.py --set wiki=data/wiki_en_heldout.jsonl --set code=data/code_heldout.jsonl \
    --prose wiki --json reports/bench_en.json mine=models/en-128k/tokenizer.json gpt-oss=data/baselines/gpt-oss.json
```

## Repository layout

```
roen_tokenizer/
  build.py           normalizer, pre-tokenizer patterns, special tokens, transformers config
  mix.py             mix-file loading, validation and interleaving
  train.py           training from a mix file
  superbpe.py        stage 2 of a multi-word (SuperBPE-style) tokenizer
  bench.py           Romanian benchmark (rai held-out set)
  bench_sets.py      benchmark on any held-out JSONL sets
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
