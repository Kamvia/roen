# File: data_prep/fetch_baselines.py
"""Download the public comparison tokenizers used in reports/bench.* from their official,
ungated Hugging Face repos (no mirrors). Each file is saved as OUT/<name>.json.

    python -I data_prep/fetch_baselines.py --out data/baselines
    python -I data_prep/fetch_baselines.py --out data/baselines --only neurograf-80k gpt-oss

Gated repos (Llama 3/4, Gemma, Aya, Command A) are not listed: accept their licence and use
your own token if you need them. Llama 3 is measured through SmolLM3, which ships the same
tokenizer.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

from huggingface_hub import hf_hub_download

BASELINES: dict[str, str] = {
    "neurograf-80k": "Neurograf/Neurograf-6B-Instruct",
    "salamandra": "BSC-LT/salamandra-2b",
    "openeurollm-256k-v2": "openeurollm/tokenizer-256k-v2",
    "openeurollm-128k-v2": "openeurollm/tokenizer-128k-v2",
    "gpt-oss": "openai/gpt-oss-20b",
    "qwen3.5": "IndexTeam/Index-Translate-2B",
    "mistral-tekken": "mistralai/Mistral-Nemo-Base-2407",
    "glm-4.5": "zai-org/GLM-4.5",
    "minimax-m2": "MiniMaxAI/MiniMax-M2",
    "deepseek-v3": "deepseek-ai/DeepSeek-V3",
    "bloom": "bigscience/bloom",
    "llama3-smollm3": "HuggingFaceTB/SmolLM3-3B",
    "olmo2": "allenai/OLMo-2-1124-7B",
    "qwen3": "Qwen/Qwen3-8B",
    "baguettotron": "PleIAs/Baguettotron",
    "gpt2": "openai-community/gpt2",
    "superbpe-200k": "UW/OLMo2-8B-SuperBPE-t180k",
    "cl100k-olmo2": "allenai/OLMo-2-1124-7B",
}


def fetch(repo: str, dest: Path, retries: int = 5) -> None:
    for attempt in range(retries):
        try:
            path = hf_hub_download(repo_id=repo, filename="tokenizer.json")
            shutil.copyfile(path, dest)
            return
        except Exception as exc:  # noqa: BLE001 - HTTP and network errors vary
            if attempt == retries - 1:
                raise
            wait = min(60, 5 * 2 ** attempt)
            print(f"  retry in {wait}s ({type(exc).__name__})", flush=True)
            time.sleep(wait)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--only", nargs="*", default=None, choices=sorted(BASELINES))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    failed = 0
    for name in args.only or BASELINES:
        dest = args.out / f"{name}.json"
        try:
            fetch(BASELINES[name], dest)
            print(f"{name}: {BASELINES[name]} -> {dest}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"{name}: FAILED ({type(exc).__name__})")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
