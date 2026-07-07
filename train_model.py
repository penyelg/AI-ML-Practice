import pandas as pd
import joblib
import numpy as np
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report


def combine_title_and_text(dataframe):
    if "title" in dataframe:
        title = dataframe["title"].fillna("").astype(str)
    else:
        title = pd.Series("", index=dataframe.index)

    text = dataframe["text"].fillna("").astype(str)
    return (title.str.strip() + " " + text.str.strip()).str.strip()


fake = pd.read_csv("dataset/Fake.csv")
real = pd.read_csv("dataset/True.csv")
local_examples = pd.read_csv("dataset/news.csv")
google_fact_checks_path = Path("dataset/google_fact_checks.csv")

fake["label"] = "Fake"
real["label"] = "Real"

df = pd.concat([fake, real], ignore_index=True)

df = df.dropna(subset=["text", "label"])
local_examples = local_examples.dropna(subset=["text", "label"])
if google_fact_checks_path.exists():
    google_examples = pd.read_csv(google_fact_checks_path)
    google_examples = google_examples[google_examples["label"].isin(["Fake", "Real"])]
    google_examples = google_examples.dropna(subset=["text", "label"])
    local_examples = pd.concat([local_examples, google_examples], ignore_index=True)

texts = combine_title_and_text(df)
labels = df["label"]
local_texts = local_examples["text"].fillna("").astype(str)
local_labels = local_examples["label"]

text_train, text_test, y_train, y_test = train_test_split(
    texts,
    labels,
    test_size=0.2,
    random_state=42,
    stratify=labels,
)

text_train = pd.concat(
    [text_train.reset_index(drop=True), local_texts.reset_index(drop=True)],
    ignore_index=True,
)
y_train = pd.concat(
    [y_train.reset_index(drop=True), local_labels.reset_index(drop=True)],
    ignore_index=True,
)

sample_weight = np.ones(len(y_train))
if len(local_labels) > 0:
    sample_weight[-len(local_labels):] = 100

vectorizer = TfidfVectorizer(
    stop_words="english",
    max_df=0.85,
    min_df=1,
    max_features=50000,
    ngram_range=(1, 2),
    sublinear_tf=True,
)

X_train = vectorizer.fit_transform(text_train)
X_test = vectorizer.transform(text_test)

model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    C=4.0,
    solver="liblinear",
)

model.fit(X_train, y_train, sample_weight=sample_weight)

predictions = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, predictions))
print(classification_report(y_test, predictions))

local_predictions = model.predict(vectorizer.transform(local_texts))
print("Local example accuracy:", accuracy_score(local_labels, local_predictions))

joblib.dump(model, "model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")

print("Model saved successfully.")
