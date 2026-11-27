"""Run exclusively in GitHub Actions; upload one complete, versioned model snapshot."""
import json
import os
from pathlib import Path
from huggingface_hub import HfApi
from huggingface_hub.errors import RepositoryNotFoundError


def main():
    token = os.environ.get("HF_TOKEN")
    repo_id = os.environ.get("HF_REPO_ID")
    if not token or not repo_id or "/" not in repo_id:
        raise RuntimeError("Configure the HF_TOKEN Actions secret and HF_REPO_ID repository variable")
    if os.environ.get("GITHUB_ACTIONS") != "true":
        raise RuntimeError("Model deployment is performed by GitHub Actions only")
    root = Path("model")
    metrics = json.loads((root/"metrics.json").read_text())
    config = json.loads((root/"config.json").read_text())
    provenance = json.loads((root/"data_provenance.json").read_text())
    split = metrics["split_sizes"]
    card = f"""---
license: mit
language: en
tags:
- sentiment-analysis
- pytorch
- tf-idf
- github-actions
---
# IMDB sentiment neural network

Author: **Yao Qiqi (26723820)**.

TF-IDF (up to 6,000 unigram/bigram features) and a 64-unit feedforward neural
network trained using the course's `imdb_top_500.csv`. After deduplication the
stratified split contains {split['train']} training, {split['validation']} validation
and {split['test']} test reviews. The only input feature source is review text.
Vocabulary and IDF see training data only. Validation loss chooses the checkpoint.

## Held-out results from this CI run

- Test accuracy: **{metrics['test_accuracy']:.4f}**
- Positive-class F1: **{metrics['test_f1_positive']:.4f}**
- Majority-class baseline accuracy: {metrics['majority_baseline_accuracy']:.4f}
- Best epoch: {metrics['best_epoch']}

These are in-domain movie-review results, not evidence of reliability on news,
Chinese text, sarcasm, mixed sentiment or other domains. Probabilities are not calibrated.
See `metrics.json` for the confusion matrix and validation history.

## Reproduce and predict

Code: https://github.com/Seven17777/imdb-sentiment-nn

Download this repository into a trusted local directory and install `requirements.txt`.
Then run `python predict.py --model-dir . "An excellent movie"`.
The classifier is a custom PyTorch MLP, not a Transformers pipeline.
`vectorizer.pkl` uses pickle; load it only if you trust this repository.

## Data and provenance

Course dataset: [`session-400/datasets/imdb_top_500.csv`]({provenance['source_url']}).
Dataset terms are separate from this project's code; this is an academic exercise.
No review text is redistributed in this model repository.
`data_provenance.json`, `splits.json`, `config.json` and `checksums.json` record
the fixed dataset revision, row IDs, seed, source commit and artifact hashes.

Source commit: `{config['source_commit']}`.

Training and upload run: {config['actions_run_url']}

All model updates are produced and uploaded automatically by GitHub Actions.
"""
    (root/"README.md").write_text(card, encoding="utf8")
    api = HfApi(token=token)
    identity = api.whoami()["name"]
    if repo_id.split("/")[0] != identity:
        raise RuntimeError("HF_REPO_ID must be in the authenticated student's personal account")
    try:
        api.repo_info(repo_id, repo_type="model")
    except RepositoryNotFoundError:
        api.create_repo(repo_id, repo_type="model", exist_ok=True, private=False)
    result = api.upload_folder(repo_id=repo_id, repo_type="model", folder_path=root,
                               commit_message=f"CI model from {config['source_commit'][:12]}",
                               ignore_patterns=[".gitkeep", "__pycache__/**"])
    print("Model:", f"https://huggingface.co/{repo_id}")
    print("Hub commit:", result.oid)


if __name__ == "__main__":
    main()
