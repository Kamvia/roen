# File: data_prep/fetch_en2.py
"""Stream English FineWeb-Edu text from one shard, skipping the row groups already used."""
import sys
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

fs = HfFileSystem()
path = "datasets/HuggingFaceFW/fineweb-edu/sample/10BT/000_00000.parquet"
target, skip_chars, out_path = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
seen = total = 0
with fs.open(path, "rb", block_size=16 * 1024 * 1024) as f, open(out_path, "w", encoding="utf-8") as out:
    pf = pq.ParquetFile(f)
    for rg in range(pf.num_row_groups):
        texts = pf.read_row_group(rg, columns=["text"]).column("text").to_pylist()
        n = sum(len(t) for t in texts)
        if seen < skip_chars:
            seen += n
            continue
        for t in texts:
            out.write(t.replace("\n", "\\n") + "\n")
            total += len(t)
        if total >= target:
            break
print("en chars", total)
