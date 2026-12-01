"""Train and compare small sentiment classifiers for Latin-script Darija."""

import argparse
import re
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline


DEMO_DATA = Path(__file__).resolve().parent / "examples" / "demo_comments.csv"
LABELS = {"negative", "positive"}


def clean_text(text: str) -> str:
    text = re.sub(r"[^a-z0-9\s]", " ", text.lower())
    return " ".join(text.split())


def load_comments(path: Path) -> pd.DataFrame:
    data = pd.read_csv(path, usecols=["text", "label"], dtype="string")
    if data.isna().any().any() or set(data["label"]) != LABELS:
        raise ValueError("Every row needs text and a label, and both positive and negative labels are required.")
    data["text"] = data["text"].map(clean_text)
    if data["text"].eq("").any():
        raise ValueError("Every comment must contain Latin-script text or digits after cleaning.")
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEMO_DATA, help="CSV with text and label columns")
    parser.add_argument("--comment", action="append", default=[], help="Comment to classify; may be repeated")
    args = parser.parse_args()

    try:
        data = load_comments(args.data)
        x_train, x_test, y_train, y_test = train_test_split(
            data["text"], data["label"], test_size=0.2, random_state=42, stratify=data["label"],
        )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    candidates = {
        "TF-IDF + logistic regression (unigrams)": make_pipeline(
            TfidfVectorizer(), LogisticRegression(),
        ),
        "TF-IDF + logistic regression (unigrams and bigrams)": make_pipeline(
            TfidfVectorizer(ngram_range=(1, 2)), LogisticRegression(),
        ),
        "TF-IDF + MLP (unigrams and bigrams)": make_pipeline(
            TfidfVectorizer(ngram_range=(1, 2)), MLPClassifier(
                hidden_layer_sizes=(64, 32), max_iter=500, random_state=42,
            ),
        ),
    }
    if args.data.resolve() == DEMO_DATA:
        print("Fictional sample. Scores are for demonstration only.")
    print(f"Training examples: {len(x_train)} | Held-out examples: {len(x_test)}")

    scores = {}
    for name, pipeline in candidates.items():
        pipeline.fit(x_train, y_train)
        scores[name] = accuracy_score(y_test, pipeline.predict(x_test))
        print(f"{name}: {scores[name]:.1%}")

    best_name = max(scores, key=scores.__getitem__)
    best = candidates[best_name]
    print(f"\nSelected on this split: {best_name}")
    print(classification_report(y_test, best.predict(x_test), zero_division=0))

    for comment in args.comment:
        cleaned = clean_text(comment)
        if cleaned:
            print(f"{comment!r} -> {best.predict([cleaned])[0]}")
        else:
            print(f"{comment!r} -> skipped (no Latin-script text or digits)")


if __name__ == "__main__":
    main()
