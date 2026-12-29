# File: data_prep/fetch_ro.py
import sys, json
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem
fs = HfFileSystem()
path = "datasets/HuggingFaceFW/fineweb-2/data/ron_Latn/train/000_00001.parquet"
target_chars = int(sys.argv[1])
out = open(sys.argv[2], "w", encoding="utf-8")
with fs.open(path, "rb", block_size=16 * 1024 * 1024) as f:
    pf = pq.ParquetFile(f)
    print("row groups", pf.num_row_groups, "rows", pf.metadata.num_rows, flush=True)
    total = 0
    for rg in range(pf.num_row_groups):
        tbl = pf.read_row_group(rg, columns=["text"])
        for t in tbl.column("text").to_pylist():
            out.write(json.dumps({"text": t}, ensure_ascii=False) + "\n")
            total += len(t)
        print("rg", rg, "chars", total, flush=True)
        if total >= target_chars:
            break
out.close()
