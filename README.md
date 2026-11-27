# IMDB Sentiment Neural Network — GitHub Actions → Hugging Face

**Yao Qiqi · 26723820**

Course practice: train and deploy an English movie-review sentiment neural network
automatically. A push to `main` prepares the data, trains a PyTorch feedforward
classifier, evaluates a held-out test set, saves artifacts, and uploads one snapshot
to Hugging Face. No manual model upload is needed.

## Pipeline

1. Download the course's `session-400/datasets/imdb_top_500.csv` at a fixed revision
   and verify its SHA-256 before training.
2. Remove exact duplicate reviews, then stratify into approximately 70% train /
   15% validation / 15% test. Use review text as input and leave ratings out.
3. Fit TF-IDF (6,000 unigrams/bigrams) on training documents only.
4. Train a 64-unit ReLU MLP with dropout and AdamW on CPU. Validation loss selects
   the checkpoint; evaluate the test set once after selection.
5. Verify artifact reload produces the same probabilities as the in-memory model.
6. Save `model.pt`, `vectorizer.pkl`, `config.json`, `metrics.json`, split row IDs,
   data provenance, checksums and inference code; upload automatically from Actions.

Metrics are written by the actual training run. There are no invented accuracy numbers.
See the Actions logs, downloadable artifact and the Hugging Face model card.

## One-time account setup

In this repository's **Settings → Secrets and variables → Actions**:

- Secret `HF_TOKEN`: a Hugging Face token with permission to create/write your model repository.
- Variable `HF_REPO_ID`: `your-hf-username/imdb-sentiment-nn`.

Run **Actions → Train and upload IMDB neural network → Run workflow**, or push a
code update. Missing deployment credentials fail clearly after retaining the trained
artifact. Never put the token into a code file, issue, log, or chat.

## Local inference

Install Python 3.12 dependencies, download the trusted CI/model-Hub artifact into
`model/`, then run:

```bash
python -m pip install -r requirements.txt
python predict.py "This movie is wonderful" "The story is dull and disappointing"
```

For development, `python prepare_data.py` then `python train.py` reproduce the
pipeline. Submitted model updates are trained and uploaded through Actions.

## Interpretation and limitations

- Binary negative/positive labels; no neutral class or calibrated confidence.
- Bag-of-ngrams loses word order and struggles with negation, sarcasm and mixed opinions.
- The held-out subset comes from the course CSV and is small. Exact deduplication
  does not eliminate near duplicates. The metric applies to this particular split.
- This is an academic model; dataset terms and citation are in `data/README.md`.
- The TF-IDF pickle must only be loaded from a trusted source.

Final submission: **Name + this GitHub repository URL + the configured Hugging Face model URL**.
