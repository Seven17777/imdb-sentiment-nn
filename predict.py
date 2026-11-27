"""Reload the trusted CI artifact and predict sentiment on English movie reviews."""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import torch
from network import SentimentNetwork
from preprocessing import clean_text


class Predictor:
    def __init__(self, model_dir="model"):
        root = Path(model_dir)
        self.config = json.loads((root/"config.json").read_text())
        # Pickle is executable: load only our trusted artifact, never arbitrary uploads.
        with (root/"vectorizer.pkl").open("rb") as stream:
            self.vectorizer = pickle.load(stream)
        self.model = SentimentNetwork(self.config["input_dim"], self.config["hidden_dim"])
        self.model.load_state_dict(torch.load(root/"model.pt", map_location="cpu", weights_only=True))
        self.model.eval()

    def probabilities(self, texts):
        features = self.vectorizer.transform([clean_text(t) for t in texts]).toarray().astype(np.float32)
        with torch.inference_mode():
            return self.model(torch.from_numpy(features)).softmax(1).numpy()

    def predict(self, texts):
        probs = self.probabilities(texts)
        return [{"label": self.config["labels"][str(int(p.argmax()))],
                 "positive_probability": float(p[1])} for p in probs]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("text", nargs="+")
    parser.add_argument("--model-dir", default="model")
    args = parser.parse_args()
    print(json.dumps(Predictor(args.model_dir).predict(args.text), indent=2))
