"""Train a TF-IDF sentiment baseline on reproducible synthetic reviews."""

from __future__ import annotations

import random

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline


POSITIVE = [
    "excellent",
    "great",
    "helpful",
    "smooth",
    "reliable",
    "delightful",
    "impressive",
    "solid",
]
NEGATIVE = [
    "poor",
    "frustrating",
    "unhelpful",
    "slow",
    "unreliable",
    "disappointing",
    "confusing",
    "broken",
]
SUBJECTS = [
    "the support team",
    "the checkout process",
    "the mobile app",
    "the delivery service",
    "the product quality",
    "the setup guide",
    "the replacement process",
    "the overall experience",
]
ENDINGS = [
    "and I would recommend it",
    "and I would use it again",
    "but it needs a little polish",
    "after trying it for a week",
    "compared with my last order",
    "when I needed help",
]


def make_reviews(seed: int = 71, per_class: int = 320) -> pd.DataFrame:
    rng = random.Random(seed)
    rows = []
    for label, adjectives in (("positive", POSITIVE), ("negative", NEGATIVE)):
        for _ in range(per_class):
            adjective = rng.choice(adjectives)
            subject = rng.choice(SUBJECTS)
            ending = rng.choice(ENDINGS)
            templates = (
                f"The {subject} was {adjective} {ending}.",
                f"I found {subject} {adjective} {ending}.",
                f"My experience with {subject} felt {adjective} {ending}.",
            )
            rows.append({"text": rng.choice(templates), "sentiment": label})
    rng.shuffle(rows)
    return pd.DataFrame(rows)


def main() -> None:
    reviews = make_reviews()
    x_train, x_test, y_train, y_test = train_test_split(
        reviews["text"],
        reviews["sentiment"],
        test_size=0.25,
        random_state=71,
        stratify=reviews["sentiment"],
    )
    model = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, stop_words="english"),
        LogisticRegression(max_iter=1000, random_state=71),
    )
    model.fit(x_train, y_train)
    print(f"Synthetic reviews: {len(reviews):,}")
    print(f"Holdout reviews: {len(y_test):,}")
    print(classification_report(y_test, model.predict(x_test), zero_division=0))
    print("Metrics reflect templated synthetic text, not real customer feedback.")
    print("\nExample predictions:")
    for text in (
        "The support team was helpful and reliable",
        "The mobile app was confusing and slow",
    ):
        print(f"  {model.predict([text])[0]:8} | {text}")


if __name__ == "__main__":
    main()
