"""
Download WikiText-2 (raw) into data/ under the file names the experiments expect.

    python code/get_data.py

The model weights (HuggingFaceTB/SmolLM2-135M) are downloaded by transformers on first use.
"""
import os
import shutil
import sys

from huggingface_hub import hf_hub_download

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(HERE), "data")
os.makedirs(DATA, exist_ok=True)

for split in ["train", "validation", "test"]:
    dst = os.path.join(DATA, f"wikitext2_{split}.parquet")
    if os.path.exists(dst):
        print("have", dst)
        continue
    src = hf_hub_download(
        "Salesforce/wikitext",
        f"wikitext-2-raw-v1/{split}-00000-of-00001.parquet",
        repo_type="dataset",
    )
    shutil.copy(src, dst)
    print("wrote", dst)
