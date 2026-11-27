# Data preparation

`python prepare_data.py` produces `imdb_balanced_10k.csv`, one of the course's
prescribed dataset formats. The course did not include the CSV in its public tree,
so this project reconstructs a balanced 10k subset from Stanford's original IMDB
training split at commit `e6281661ce1c48d982bc483cf8a173c1bbeb5d31`.

HTML is stripped, casefold-identical reviews are deduplicated, conflicting-label
groups are removed, then 5,000 reviews per class are sampled with seed 26723820.
Source row numbers and the CSV SHA-256 are recorded. The original IMDB test split
is unused. Project metrics refer to our held-out 1,500-row subset, not that official test split.

Source: https://huggingface.co/datasets/stanfordnlp/imdb

Original dataset and terms: https://ai.stanford.edu/~amaas/data/sentiment/

Citation: Maas et al., *Learning Word Vectors for Sentiment Analysis*, ACL 2011.
Dataset rights and terms remain with the original source. CSV review text is
downloaded during CI and is not committed to this repository or the model Hub.
