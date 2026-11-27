"""Create a reproducible, deduplicated balanced 10k IMDB course dataset."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download

from preprocessing import clean_text

REVISION = "e6281661ce1c48d982bc483cf8a173c1bbeb5d31"
SEED = 26723820
DATA = Path("data/imdb_balanced_10k.csv")


def main():
    source = hf_hub_download(
        "stanfordnlp/imdb", "plain_text/train-00000-of-00001.parquet",
        repo_type="dataset", revision=REVISION,
    )
    frame = pd.read_parquet(source).reset_index(names="source_row")
    frame["review"] = frame["text"].map(clean_text)
    frame["fingerprint"] = frame["review"].str.casefold()
    # Conflicting-label duplicate groups are removed, rather than arbitrarily relabeled.
    consistent = frame.groupby("fingerprint")["label"].transform("nunique").eq(1)
    frame = frame[consistent].drop_duplicates("fingerprint").copy()
    rng = np.random.default_rng(SEED)
    selected = []
    for label in (0, 1):
        pool = frame[frame.label.eq(label)].sort_values("source_row")
        if len(pool) < 5000:
            raise ValueError("Not enough distinct reviews for the balanced 10k dataset")
        selected.append(pool.iloc[rng.choice(len(pool), 5000, replace=False)])
    result = pd.concat(selected).sort_values("source_row")[["source_row", "review", "label"]]
    DATA.parent.mkdir(exist_ok=True)
    result.to_csv(DATA, index=False, lineterminator="\n")
    provenance = {
        "dataset": "stanfordnlp/imdb", "revision": REVISION, "source_split": "train",
        "source_file": "plain_text/train-00000-of-00001.parquet",
        "seed": SEED, "rows": len(result), "negative": 5000, "positive": 5000,
        "csv_sha256": hashlib.sha256(DATA.read_bytes()).hexdigest(),
        "selection": "clean HTML; remove conflicting labels; casefold exact dedup; sample 5000/class",
        "license": "Original Stanford Large Movie Review Dataset terms; academic course use",
        "source_url": "https://huggingface.co/datasets/stanfordnlp/imdb",
    }
    Path("data/provenance.json").write_text(json.dumps(provenance, indent=2)+"\n", encoding="utf8")
    print(json.dumps(provenance, indent=2))


if __name__ == "__main__":
    main()
