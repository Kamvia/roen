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

Clitic entity experiment (ro 70% / en 30%, an 80M-character slice of the `roen-*` mix, [`mixes/ro-en-80m.toml`](mixes/ro-en-80m.toml)):

| Model | Tokenizer | Trainer |
|---|---|---|
| `roen-bpe80m-{64k,96k,128k}` | Byte-level BPE (control) | `roen_tokenizer/train.py` |
| `roen-ent-{64k,128k}` | BPE with clitic units | `roen_tokenizer/train.py --entities` |
| `roen-sb80m-128k` | Multi-word BPE (SuperBPE): 96k stage 1 + 32k cross-word merges (control) | `roen_tokenizer/superbpe.py` |
| `roen-ent-sb-128k` | Multi-word BPE over clitic units: 96k stage 1 + 32k cross-word merges | `roen_tokenizer/superbpe.py` on a `--entities` stage 1 |

Clitic units: every Romanian clitic cluster (`s-a`, `l-am`, `într-o`, `ți-le`) and elision (`de-aia`, `pe-acolo`; `n-` + `are`) is replaced before tokenization by one invariant unit, so `S-a`, `s-a`, `si-a`, `S–a` and `S'a` share it; marker units carry capitals, missing diacritics, the joining mark and unusual spacing, and text round-trips exactly. Clitics after a word (`spune-mi`) get no unit: the pre-tokenizer already keeps each one as its own token. The 626 units come from the grammar in `roen_tokenizer/clitics.py` (`grammar_units()`), not from frequency: 285 never occur in the 80M slice. Each unit is one Private Use Area-A code point, an ordinary vocabulary token that the pre-tokenizer keeps alone, so the multi-word stage can merge it with its neighbours (`⟦s-a⟧ dus`, `⟦într-o⟧ zi`, `⟦^⟧⟦l-am⟧`). Use these models through the wrapper, not the bare `tokenizer.json`:

```python
from pathlib import Path
from roen_tokenizer.clitics import EntityTokenizer
tok = EntityTokenizer.from_dir(Path("models/roen-ent-sb-128k"))
ids = tok.encode("S-a dus și l-am văzut.")
tok.decode(ids)
```

On rai's curated held-out set (3,126 documents), tokens against the same-size control trained on the same data:

| Tokenizer | Tokens per word | vs control |
|---|---:|---:|
| `roen-ent-64k` | 1.693 | -0.48% |
| `roen-ent-128k` | 1.592 | -0.51% |
| `roen-sb80m-128k` | 1.413 | -11.74% |
| `roen-ent-sb-128k` | 1.409 | -11.99% |

Transition point (stage-1 vocabulary of the 128k multi-word models), clitic units + multi-word: 112k+16k -10.82%, 96k+32k -11.75%, 80k+48k -11.76%; 96k+32k is used. The `roen-ent-*` models also mark capitalized and all-caps words (`Ajută` -> `w^_` + ` ajută`) where the capital form costs a token more than the mid-sentence form; without these markers: 64k -0.36%, 128k -0.42%, multi-word -11.75%. Whether models learn better from the units is what the proxy ablation in rai-lab tests.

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

## Tokenization approaches for a Romanian LLM

Five approaches were compared on the same 150M-character samples, with identical normalizer, pre-tokenizer and byte-level alphabet (models in [`models/compare/`](models/compare)):

- **BPE**: the roen default.
- **Unigram**: the SentencePiece algorithm, trained in the roen pipeline and with the `sentencepiece` library.
- **Morphology-aware Unigram**: Unigram whose candidate vocabulary also contains Romanian inflectional endings (from the UD Romanian-RRT train/dev splits) and stems induced from the corpus, re-estimated by Viterbi training.
- **Hybrid**: the morphology-aware candidates plus the most frequent whole words. Common forms stay single tokens; a rarer word can fall back to stem + ending. Nothing forces a token to be a morpheme: all pieces compete on usage.
- **Control**: the same re-estimation with no morphological candidates, to separate the effect of morphology from that of the training procedure.

**Gold morphology** ([`reports/morph_ud.txt`](reports/morph_ud.txt)): 2,582 noun, adjective and verb forms from the UD Romanian-RRT **test** split (3,651 occurrences), split into stem | ending from their lemma (`articol|ul`, `produs|ele`, `trec|ut`). *Bad cuts*: words cut inside the stem or not at the stem boundary. Tokens per word is on the full rai curated set ([`reports/bench_ro_algorithms.txt`](reports/bench_ro_algorithms.txt)).

| Tokenizer | Vocab | Kept whole | Bad cuts (gold) | ro tok/word |
|---|---:|---:|---:|---:|
| Hybrid 96k (ro-en-code-math) | 96k | 76.9% | **11.5%** | 1.793 |
| `roen-code-math-128k` (BPE) | 128k | **85.4%** | 12.8% | **1.584** |
| Neurograf (BPE) | 80k | 85.1% | 13.3% | 1.952 |
| `roen-code-math-96k` (BPE) | 96k | 81.0% | 16.4% | 1.619 |
| BPE 96k (same 150M sample) | 96k | 79.0% | 18.2% | 1.626 |
| Hybrid 32k (ro) | 32k | 68.1% | 18.8% | 1.943 |
| SentencePiece Unigram 32k (ro) | 32k | 66.3% | 19.6% | 2.175 |
| Unigram 96k (ro-en-code-math) | 96k | 50.5% | 21.7% | 1.885 |
| Unigram 32k (ro) | 32k | 47.2% | 25.1% | 2.003 |
| Morphology-aware Unigram 32k (ro) | 32k | 49.0% | 25.1% | 1.994 |
| Control (re-estimated, no morphology) 32k | 32k | 49.1% | 25.4% | 1.999 |
| BPE 32k (ro) | 32k | 64.9% | 30.8% | 1.787 |
| Salamandra | 256k | 39.2% | 48.4% | 1.856 |
| GPT-OSS | 200k | 9.7% | 72.2% | 2.063 |

**Findings**

1. **Morphological seeding alone does nothing.** The morphology-aware Unigram scores the same as standard Unigram and as the control (25.1% vs 25.1% vs 25.4% bad cuts). Unigram already discovers Romanian endings on its own.
2. **The hybrid is the best morphological tokenizer.** At 96k it has the fewest bad cuts of any tokenizer tested (11.5%), and it beats plain Unigram on both axes: fewer bad cuts and 4.9% fewer tokens.
3. **Morphology still costs tokens.** The 96k hybrid uses 10.3% more tokens than BPE on the same data on Romanian, 7.6% more on English, and is 17% less efficient on code. At 32k the gap is 8.7%.
4. **Vocabulary size matters more than the algorithm.** BPE at 128k keeps 85% of inflected forms whole and reaches 12.8% bad cuts with the best compression, almost matching the 96k hybrid.
5. **Unigram's reputation comes from noun endings.** On a narrower noun-only heuristic ([`reports/morph_ro.txt`](reports/morph_ro.txt)) Unigram looks much better (2.9% bad cuts at 96k); on the gold test with verbs and adjectives, its advantage disappears.

**Recommendation:** for a Romanian LLM, use BPE at 96k–128k (`roen-code-math-128k`). Its morphology is close to the best, and it uses 10% fewer tokens, which is 10% less training and inference compute. The 96k hybrid is the only alternative worth testing further, and only with a model-level experiment: train two small models (e.g. 150M parameters) at equal compute, one per tokenizer, and compare bits per character on Romanian held-out text. Tokenizer metrics alone cannot decide whether 1.3 points fewer bad cuts are worth 10% more tokens.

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

Morphology-aware Unigram and hybrid (needs a clone of [UD Romanian-RRT](https://github.com/UniversalDependencies/UD_Romanian-RRT); only its train and dev splits are used for training):

```bash
git clone --depth 1 https://github.com/UniversalDependencies/UD_Romanian-RRT data/UD_Romanian-RRT
python -I roen_tokenizer/train_morph.py --mix mixes/ro.toml --ud data/UD_Romanian-RRT --vocab-size 32000 --out models/my-morph-32k
python -I roen_tokenizer/train_morph.py --mix mixes/ro.toml --ud data/UD_Romanian-RRT --vocab-size 32000 --whole-words 20000 --out models/my-hybrid-32k
python -I roen_tokenizer/morph_ud.py --ud data/UD_Romanian-RRT hybrid=models/my-hybrid-32k/tokenizer.json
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
  morph_ro.py        Romanian morphology heuristic (noun endings, rai held-out set)
  morph_ud.py        Romanian gold morphology test (UD Romanian-RRT test split)
  ro_morph.py        stem | ending splits and ending lexicon from UD treebanks
  train_morph.py     morphology-aware Unigram and hybrid tokenizers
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
models/              trained tokenizers (models/compare: Romanian algorithm comparison models)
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
- Romanian morphology from [UD Romanian-RRT](https://github.com/UniversalDependencies/UD_Romanian-RRT) (CC BY-SA 4.0): endings from the train and dev splits, the gold test from the test split. The treebank is not included in this repository.
- Built with Hugging Face [`tokenizers`](https://github.com/huggingface/tokenizers).
