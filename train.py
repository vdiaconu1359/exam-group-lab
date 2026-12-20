"""Train on the pinned Kaggle dataset, verify predictions and export JSON."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from predictor import SUBJECTS, probabilities

ROOT = Path(__file__).resolve().parent
CSV = ROOT / "data" / "StudentsPerformance.csv"
DIGEST = "ade5869dba8b2d3e2b96379359fb2f61cb0308e8394d9b1ba37e174cfe3bee69"
SLUG = "spscientist/students-performance-in-exams"
URLS = [f"https://{host}/api/v1/datasets/download/{SLUG}" for host in
        ("www.kaggle.com", "kaggle.com")]
URLS.append(f"https://api.kaggle.com/v1/datasets/download/{SLUG}")


def dataset():
    if CSV.exists():
        data = CSV.read_bytes()
    else:
        for url in URLS:
            try:
                with urlopen(url, timeout=30) as response:
                    with ZipFile(io.BytesIO(response.read())) as archive:
                        data = archive.read(CSV.name)
                break
            except Exception as exc:
                print(f"Download failed ({type(exc).__name__}). Trying next endpoint.")
        else:
            raise RuntimeError(f"Download {CSV.name} from Kaggle into data/ and retry.")
    if hashlib.sha256(data).hexdigest() != DIGEST:
        raise ValueError("Unexpected dataset checksum. Check the version before training.")
    CSV.parent.mkdir(exist_ok=True)
    if not CSV.exists():
        CSV.write_bytes(data)
    records = list(csv.DictReader(io.StringIO(data.decode("utf-8"))))
    x = [[int(row[s + " score"]) for s in SUBJECTS] for row in records]
    y = [row["race/ethnicity"] for row in records]
    return np.asarray(x), np.asarray(y)


def train():
    x, y = dataset()
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42, stratify=y
    )
    pipeline = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, tol=1e-9))
    pipeline.fit(x_train, y_train)
    scaler, classifier = pipeline.steps[0][1], pipeline.steps[1][1]
    pred = pipeline.predict(x_test)
    majority = max(classifier.classes_, key=list(y_train).count)
    metrics = {
        "train_size": len(x_train), "test_size": len(x_test),
        "correct": int(sum(pred == y_test)),
        "accuracy": accuracy_score(y_test, pred),
        "baseline_class": str(majority),
        "baseline_accuracy": float(np.mean(y_test == majority)),
        "macro_f1": round(f1_score(y_test, pred, average="macro"), 4),
        "confusion_matrix": confusion_matrix(y_test, pred, labels=classifier.classes_).tolist(),
    }
    model = {
        "features": list(SUBJECTS), "classes": classifier.classes_.tolist(),
        "mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
        "weights": classifier.coef_.tolist(), "bias": classifier.intercept_.tolist(),
        "metrics": metrics,
    }
    exported = [list(probabilities(model, row).values()) for row in x_test]
    np.testing.assert_allclose(exported, pipeline.predict_proba(x_test), atol=1e-10)
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify committed model against a fresh fit")
    args = parser.parse_args()
    fitted = train()
    path = ROOT / "model.json"
    if args.check:
        saved = json.loads(path.read_text())
        for field in ("features", "classes", "metrics"):
            if saved[field] != fitted[field]:
                raise ValueError(f"Stale {field}. Run python train.py and commit model.json.")
        for field in ("mean", "scale", "weights", "bias"):
            np.testing.assert_allclose(saved[field], fitted[field], rtol=1e-5, atol=1e-6)
        print("Committed model matches the fresh fit.")
    else:
        path.write_text(json.dumps(fitted, indent=2) + "\n")
    print(json.dumps(fitted["metrics"], indent=2))
