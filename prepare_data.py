"""Download and prepare the course's pinned imdb_top_500.csv."""
import base64
import hashlib
import io
import json
from pathlib import Path
from urllib.request import Request, urlopen

import pandas as pd

from preprocessing import clean_text

COURSE = "lundechen/data_engineering_master_2026_fall"
REVISION = "cf10d7b5c0ba417c76723e34de49d3512766748e"
SOURCE_FILE = "session-400/datasets/imdb_top_500.csv"
SOURCE_URL = f"https://gitee.com/{COURSE}/blob/{REVISION}/{SOURCE_FILE}"
SOURCE_API = f"https://gitee.com/api/v5/repos/{COURSE}/contents/{SOURCE_FILE}?ref={REVISION}"
SOURCE_SHA256 = "23b5d6f040bcf36b648ed8fedb4cad57a6713f2b53abf07a29e947c34486178e"
SEED = 26723820
DATA = Path("data/imdb_top_500_prepared.csv")


def main():
    request = Request(SOURCE_API, headers={"User-Agent": "imdb-sentiment-nn-course-project"})
    with urlopen(request, timeout=30) as response:
        payload = json.load(response)
    raw = base64.b64decode(payload["content"])
    if hashlib.sha256(raw).hexdigest() != SOURCE_SHA256:
        raise ValueError("Course CSV is incomplete or does not match the pinned checksum")

    frame = pd.read_csv(io.BytesIO(raw)).reset_index(names="source_row")
    if len(frame) != 500 or set(frame.label.unique()) != {0, 1}:
        raise ValueError("Unexpected review count or labels in the pinned file")
    frame["review"] = frame["text"].map(clean_text)
    frame["fingerprint"] = frame["review"].str.casefold()
    consistent = frame.groupby("fingerprint")["label"].transform("nunique").eq(1)
    result = frame[consistent & frame["fingerprint"].ne("")].drop_duplicates("fingerprint")
    result = result[["source_row", "review", "label"]]
    DATA.parent.mkdir(exist_ok=True)
    result.to_csv(DATA, index=False, lineterminator="\n")
    provenance = {
        "dataset": "course imdb_top_500.csv", "revision": REVISION, "source_file": SOURCE_FILE,
        "source_url": SOURCE_URL, "source_sha256": SOURCE_SHA256, "source_rows": len(frame),
        "csv_sha256": hashlib.sha256(DATA.read_bytes()).hexdigest(), "prepared_rows": len(result),
        "label_counts": {str(label): int(count) for label, count in result.label.value_counts().items()},
        "preparation": "clean HTML, then remove empty reviews, conflicting labels and exact casefold duplicates",
        "features": "review text only, with ratings excluded",
    }
    Path("data/provenance.json").write_text(json.dumps(provenance, indent=2)+"\n", encoding="utf8")
    print(json.dumps(provenance, indent=2))


if __name__ == "__main__":
    main()
