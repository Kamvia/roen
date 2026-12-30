# roen

**Byte-level BPE tokenizers for Romanian + English and for English**, with optional code and maths, trained on CPU from a configurable data mix.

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

English-only models (web 40% / educational 20% / Wikipedia 12% / books 8% / code 12% / maths 8%, no normalization, byte-exact round-trip):

| Model | Vocab | Numbers | Use it for |
|---|---:|---|---|
| [`en-sb-200k`](models/en-sb-200k) | 199,999 | groups of up to 3 digits | Multi-word tokens (SuperBPE-style): 18% fewer tokens than `en-200k` |
| [`en-200k`](models/en-200k) | 200,000 | groups of up to 3 digits | Best compression among single-word tokenizers |
| [`en-128k`](models/en-128k) | 128,000 | groups of up to 3 digits | **Recommended** English tokenizer |
| [`en-128k-d1`](models/en-128k-d1) | 128,000 | one digit per token | Models that need regular arithmetic |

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

## BPE vs Unigram on Romanian

Unigram (the SentencePiece algorithm) is often recommended for morphologically rich languages. To test that, the same data was tokenized by BPE and Unigram at two sizes, with identical normalizer, pre-tokenizer and 150M-character sample, plus a SentencePiece Unigram trained with the `sentencepiece` library (Llama-style settings: full character coverage, byte fallback, one digit per piece). These comparison models are in [`models/compare/`](models/compare).

**Morphology** ([`reports/morph_ro.txt`](reports/morph_ro.txt)): 2,484 inflected word types from the rai curated set whose stem also occurs on its own (`articol|ul`, `drum|urilor`, `condiții|le`; 76,572 occurrences). *Aligned* is the share of split words whose every cut falls on a morpheme boundary; *bad cuts* is the share of all test words cut inside a morpheme.

| Tokenizer | Vocab | Kept whole | Aligned (of split) | Bad cuts | ro tok/word |
|---|---:|---:|---:|---:|---:|
| Unigram 96k (ro-en-code-math) | 96k | 52.5% | **94.0%** | **2.9%** | 1.885 |
| SentencePiece Unigram 32k (ro) | 32k | 76.6% | 84.5% | 3.6% | 2.175 |
| `roen-code-math-128k` (BPE) | 128k | **94.8%** | 17.4% | 4.3% | **1.584** |
| Neurograf (BPE) | 80k | 95.0% | 9.1% | 4.6% | 1.952 |
| Unigram 32k (ro) | 32k | 50.3% | 87.9% | 6.0% | 2.003 |
| BPE 96k (same 150M sample) | 96k | 91.5% | 19.4% | 6.9% | 1.626 |
| BPE 32k (ro) | 32k | 77.8% | 13.8% | 19.1% | 1.787 |
| Salamandra | 256k | 49.3% | 35.1% | 32.9% | 1.856 |
| GPT-OSS | 200k | 5.0% | 41.0% | 56.0% | 2.063 |
| Llama 3 | 128k | 0.1% | 28.7% | 71.2% | 2.337 |

The last column is tokens per word on the full rai curated set ([`reports/bench_ro_algorithms.txt`](reports/bench_ro_algorithms.txt)).

- **Unigram cuts in the right places:** 84–94% of its splits fall on morpheme boundaries, against 14–21% for BPE. At 32k it makes far fewer bad cuts than BPE (3.6% vs 19.1%).
- **BPE cuts less often:** at 96k–128k it keeps 92–95% of inflected words whole, so its bad-cut rate (4–7%) is close to Unigram's even though its cuts are usually not morphological.
- **Unigram costs 12–16% more tokens** on Romanian on the same data (2.003 vs 1.787 tokens/word at 32k, 1.885 vs 1.626 at 96k). The SentencePiece 32k costs 22% more than BPE 32k: it has no whitespace-run tokens (legal tables at 2.76 chars/token) and no cedilla mapping at encode time.
- The morphology test is a heuristic: it covers noun endings only (`-ul`, `-le`, `-uri`, `-lor`, `-ului`, `-ilor`, `-elor`, `-urilor`) and validates stems by their presence as standalone words.

**Conclusion:** Unigram gives more linguistic segmentation; BPE gives 12–16% fewer tokens, which means proportionally less training and inference compute. roen keeps BPE; a Unigram variant can be trained with `--model unigram` where segmentation quality matters more than compression.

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
| NFC + cedilla → comma-below inside the tokenizer (`roen-*` only) | Old-style `ş ţ` input is common in Romanian; mapping only in the data pipeline leaves it fragmented at inference. English models use no normalization (`--normalizer none`), since the mapping would also change Turkish `ş` |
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

Unigram instead of BPE, on the same pipeline, or with the `sentencepiece` library:

```bash
python -I roen_tokenizer/train.py --mix mixes/ro.toml --model unigram --vocab-size 32000 --out models/my-unigram-32k
python -I roen_tokenizer/train_spm.py --mix mixes/ro.toml --vocab-size 32000 --out models/my-spm-32k
python -I roen_tokenizer/morph_ro.py --rai /path/to/rai mine=models/my-unigram-32k/tokenizer.json spm=models/my-spm-32k/spm.model
```

`--pattern` selects number splitting (`o200k`: one digit per token; `o200k-d3`: groups of up to three). `--normalizer` is `ro` (NFC + cedilla mapping), `nfc` or `none`.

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
  morph_ro.py        Romanian morphological alignment test
  train_spm.py       SentencePiece training from a mix file
  loader.py          loads tokenizer.json or SentencePiece .model files
data_prep/
  hf_stream.py       streaming Hugging Face reader with retries
  fetch_ro.py        FineWeb-2 Romanian
  fetch_en.py        FineWeb-Edu English (held-out and training)
  fetch_hf.py        any Hugging Face dataset
  prep_ro.py         normalization and held-out overlap removal
  fetch_baselines.py comparison tokenizers
mixes/               training-mix files
models/              trained tokenizers (models/compare: BPE vs Unigram comparison models)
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
