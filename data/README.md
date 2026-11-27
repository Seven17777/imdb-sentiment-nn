# Course data

`python prepare_data.py` downloads the teacher-provided
[`session-400/datasets/imdb_top_500.csv`](https://gitee.com/lundechen/data_engineering_master_2026_fall/blob/cf10d7b5c0ba417c76723e34de49d3512766748e/session-400/datasets/imdb_top_500.csv)
from the pinned Gitee commit using its public contents API. It checks the
original CSV's SHA-256 before processing it.

The source contains 500 English movie reviews, 250 per sentiment. HTML and
whitespace are normalized and one duplicate is removed before splitting.
The `label` column supplies the target. The `rating` column is excluded because
it directly exposes sentiment. Original zero-based row IDs and data checksums
are recorded in the workflow artifacts.

The course CSV is retrieved during CI. The project and Hugging Face repositories
publish the model and its provenance without redistributing the review texts.
