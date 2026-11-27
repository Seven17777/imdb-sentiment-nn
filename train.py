"""Fit on training data, select an epoch on validation data, evaluate test once."""
import copy
import hashlib
import json
import os
import pickle
import random
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, log_loss
from sklearn.model_selection import train_test_split

from network import SentimentNetwork
from prepare_data import DATA, SEED
from preprocessing import clean_text


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    frame = pd.read_csv(DATA)
    assert len(frame) == 10000 and set(frame.label.unique()) == {0, 1}
    texts = frame.review.map(clean_text)
    assert texts.str.casefold().is_unique, "Duplicate reviews must be removed before splitting"
    labels = frame.label.to_numpy()
    indices = np.arange(len(frame))
    train_idx, holdout = train_test_split(indices, test_size=.30, stratify=labels, random_state=SEED)
    val_idx, test_idx = train_test_split(holdout, test_size=.50, stratify=labels[holdout], random_state=SEED)
    # The vocabulary and IDF weights see training documents only.
    vectorizer = TfidfVectorizer(max_features=6000, ngram_range=(1, 2), min_df=2,
                                 sublinear_tf=True, dtype=np.float32)
    x_train = torch.from_numpy(vectorizer.fit_transform(texts.iloc[train_idx]).toarray())
    x_val = torch.from_numpy(vectorizer.transform(texts.iloc[val_idx]).toarray())
    y_train = torch.from_numpy(labels[train_idx]).long()
    y_val = torch.from_numpy(labels[val_idx]).long()
    model = SentimentNetwork(x_train.shape[1])
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.01)
    loss_fn = torch.nn.CrossEntropyLoss()
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(x_train, y_train), batch_size=128, shuffle=True,
        generator=torch.Generator().manual_seed(SEED),
    )
    best_loss, best_epoch, best_weights = float("inf"), 0, None
    history = []
    for epoch in range(1, 26):
        model.train()
        total_loss = 0.0
        for features, target in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(features), target)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()*len(target)
        model.eval()
        with torch.inference_mode():
            logits = model(x_val)
            val_loss = loss_fn(logits, y_val).item()
            val_acc = accuracy_score(labels[val_idx], logits.argmax(1).numpy())
        history.append({"epoch": epoch, "train_loss": total_loss/len(train_idx),
                        "validation_loss": val_loss, "validation_accuracy": val_acc})
        print(json.dumps(history[-1]), flush=True)
        if val_loss < best_loss-1e-5:
            best_loss, best_epoch = val_loss, epoch
            best_weights = copy.deepcopy(model.state_dict())
        elif epoch-best_epoch >= 5:
            break
    model.load_state_dict(best_weights)
    model.eval()
    with torch.inference_mode():
        x_test = torch.from_numpy(vectorizer.transform(texts.iloc[test_idx]).toarray())
        probabilities = model(x_test).softmax(1).numpy()
    predictions = probabilities.argmax(1)
    metrics = {
        "test_accuracy": accuracy_score(labels[test_idx], predictions),
        "test_f1_positive": f1_score(labels[test_idx], predictions),
        "test_log_loss": log_loss(labels[test_idx], probabilities),
        "confusion_matrix": confusion_matrix(labels[test_idx], predictions).tolist(),
        "confusion_matrix_order": ["negative", "positive"], "majority_baseline_accuracy": .5,
        "best_epoch": best_epoch, "best_validation_loss": best_loss,
        "split_sizes": {"train": len(train_idx), "validation": len(val_idx), "test": len(test_idx)},
        "history": history,
    }
    # A weak model should fail visibly, rather than be deployed as a successful exercise.
    if metrics["test_accuracy"] < .65:
        raise RuntimeError("Held-out accuracy is below the course project's minimum sanity threshold")
    output = Path("model")
    output.mkdir(exist_ok=True)
    torch.save(model.state_dict(), output/"model.pt")
    with (output/"vectorizer.pkl").open("wb") as stream:
        pickle.dump(vectorizer, stream, protocol=5)
    config = {
        "architecture": "TF-IDF -> Linear(64) -> ReLU -> Dropout(0.25) -> Linear(2)",
        "input_dim": x_train.shape[1], "hidden_dim": 64,
        "labels": {"0": "negative", "1": "positive"}, "seed": SEED,
        "torch_version": torch.__version__, "sklearn_version": sklearn.__version__,
        "source_commit": os.environ.get("GITHUB_SHA", "local"),
        "actions_run_url": f"https://github.com/{os.environ.get('GITHUB_REPOSITORY', 'local')}/actions/runs/{os.environ.get('GITHUB_RUN_ID', 'local')}",
        "dataset_sha256": hashlib.sha256(DATA.read_bytes()).hexdigest(),
        "evaluation": "stratified 70/15/15; vectorizer fit on train only; epoch chosen by validation loss",
    }
    splits = {name: frame.iloc[ix].source_row.tolist() for name,ix in
              [("train", train_idx), ("validation", val_idx), ("test", test_idx)]}
    for filename, obj in [("config.json", config), ("metrics.json", metrics), ("splits.json", splits)]:
        (output/filename).write_text(json.dumps(obj, indent=2)+"\n", encoding="utf8")
    shutil.copy("data/provenance.json", output/"data_provenance.json")
    for filename in ["network.py", "preprocessing.py", "predict.py", "requirements.txt", "LICENSE"]:
        shutil.copy(filename, output/filename)
    from predict import Predictor
    predictor = Predictor(output)
    smoke = predictor.predict(["A wonderful film, with excellent performances.", "A boring film with a terrible story."])
    assert len(smoke) == 2 and all(0 <= x["positive_probability"] <= 1 for x in smoke)
    np.testing.assert_allclose(predictor.probabilities(texts.iloc[test_idx].tolist()[:16]),
                               probabilities[:16], atol=1e-6)
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in output.iterdir() if p.is_file() and not p.name.startswith('.')}
    (output/"checksums.json").write_text(json.dumps(hashes, indent=2)+"\n", encoding="utf8")
    print("TEST METRICS", json.dumps({k:v for k,v in metrics.items() if k != "history"}))
    print("RELOADED INFERENCE", json.dumps(smoke))


if __name__ == "__main__":
    main()
