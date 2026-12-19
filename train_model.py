"""
train_model.py
Trains six text classifiers on the labelled resume dataset, compares them with
a held-out test split, stratified cross-validation and a truncated-resume stress test, and saves every model.

Models
------
1. Logistic Regression       (also used for keyword attribution, because it is linear)
2. Linear SVM                (wrapped in probability calibration)
3. Multinomial Naive Bayes
4. Random Forest
5. K-Nearest Neighbours      (cosine distance)
6. Gradient Boosting

Artifacts written to models/:
    tfidf_vectorizer.joblib, label_encoder.joblib
    resume_classifier.joblib      -> Logistic Regression (kept for backward compatibility)
    model_<slug>.joblib           -> one file per model
    model_metrics.json            -> comparison table + per-model reports
"""

import os
import re
import json
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix, f1_score

MODEL_DIR = "models"
DATA_PATH = "data/labeled_resumes.csv"
RANDOM_STATE = 42
STRESS_KEEP = 0.03
DEFAULT_MODEL = "Logistic Regression"


def model_slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def build_models() -> dict:
    """Return a fresh, untrained instance of each of the six models."""
    return {
        "Logistic Regression": LogisticRegression(
            C=2.0, max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "Linear SVM": CalibratedClassifierCV(
            LinearSVC(C=1.0, class_weight="balanced", random_state=RANDOM_STATE), cv=3
        ),
        "Multinomial Naive Bayes": MultinomialNB(alpha=0.1),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, class_weight="balanced", n_jobs=-1, random_state=RANDOM_STATE
        ),
        "K-Nearest Neighbors": KNeighborsClassifier(
            n_neighbors=7, metric="cosine", weights="distance", algorithm="brute"
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=60, max_depth=3, learning_rate=0.15, subsample=0.8,
            max_features="sqrt", random_state=RANDOM_STATE
        ),
    }


def clean_text(text: str) -> str:
    """Normalize text while preserving C++, C#, .NET, CI/CD, Node.js."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"\bci/cd\b", "cicd", text)
    text = re.sub(r"[^a-z0-9+.#_ \n]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def train(data_path=DATA_PATH, model_dir=MODEL_DIR, cv_folds=3, verbose=True):
    log = print if verbose else (lambda *a, **k: None)

    if not os.path.exists(data_path):
        log(f"[INFO] '{data_path}' not found. Generating synthetic dataset...")
        import generate_dataset
        generate_dataset.main(output_csv=data_path, samples_per_cat=50)

    log(f"[INFO] Loading dataset from {data_path}...")
    df = pd.read_csv(data_path).dropna(subset=["raw_text", "category"])
    log(f"[INFO] {len(df)} samples, {df['category'].nunique()} categories.")
    df["cleaned_text"] = df["raw_text"].apply(clean_text)

    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(df["category"])
    classes = list(label_encoder.classes_)
    labels = list(range(len(classes)))

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        df["cleaned_text"], y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2), max_features=6000, sublinear_tf=True,
        stop_words="english", min_df=2
    )
    X_train = vectorizer.fit_transform(X_train_raw)
    X_test = vectorizer.transform(X_test_raw)

    os.makedirs(model_dir, exist_ok=True)
    joblib.dump(vectorizer, os.path.join(model_dir, "tfidf_vectorizer.joblib"))
    joblib.dump(label_encoder, os.path.join(model_dir, "label_encoder.joblib"))

    # Stress test: keep only ~3% of the words of every test resume. Templated synthetic
    # resumes are trivially separable at full length, so this is what actually separates models.
    rng = np.random.default_rng(RANDOM_STATE)
    def _thin(text, keep=STRESS_KEEP):
        words = text.split()
        kept = [w for w in words if rng.random() < keep]
        return " ".join(kept) if kept else (words[0] if words else "")
    X_stress = vectorizer.transform([_thin(t) for t in X_test_raw])

    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_STATE)
    per_model = {}

    for name, clf in build_models().items():
        t0 = time.time()
        # Cross-validation is done on the training split only, so the test split stays unseen.
        cv_scores = cross_val_score(clf, X_train, y_train, cv=cv, scoring="f1_macro", n_jobs=1)
        clf.fit(X_train, y_train)
        train_secs = time.time() - t0

        t1 = time.time()
        y_pred = clf.predict(X_test)
        predict_ms = (time.time() - t1) / max(X_test.shape[0], 1) * 1000

        acc = accuracy_score(y_test, y_pred)
        stress_acc = accuracy_score(y_test, clf.predict(X_stress))
        report = classification_report(
            y_test, y_pred, labels=labels, target_names=classes,
            output_dict=True, zero_division=0
        )
        cm = confusion_matrix(y_test, y_pred, labels=labels).tolist()

        per_model[name] = {
            "accuracy": round(float(acc), 4),
            "macro_f1": round(float(report["macro avg"]["f1-score"]), 4),
            "weighted_f1": round(float(report["weighted avg"]["f1-score"]), 4),
            "stress_accuracy": round(float(stress_acc), 4),
            "cv_macro_f1_mean": round(float(cv_scores.mean()), 4),
            "cv_macro_f1_std": round(float(cv_scores.std()), 4),
            "train_seconds": round(train_secs, 2),
            "predict_ms_per_resume": round(predict_ms, 3),
            "confusion_matrix": cm,
            "classification_report": report,
        }
        joblib.dump(clf, os.path.join(model_dir, f"model_{model_slug(name)}.joblib"))
        if name == DEFAULT_MODEL:
            joblib.dump(clf, os.path.join(model_dir, "resume_classifier.joblib"))
        log(f"[MODEL] {name:<26} test acc {acc:.3f} | cv macro-F1 {cv_scores.mean():.3f} "
            f"+/- {cv_scores.std():.3f} | stress acc {stress_acc:.3f} | {train_secs:5.1f}s")

    # Best by cross-validated macro F1; ties broken by accuracy on the truncated-resume stress test.
    best_name = max(per_model, key=lambda n: (per_model[n]["cv_macro_f1_mean"], per_model[n]["stress_accuracy"]))
    active = per_model[DEFAULT_MODEL]

    metrics_payload = {
        # Top-level keys describe the default model so older code keeps working.
        "default_model": DEFAULT_MODEL,
        "best_model_by_cv": best_name,
        "accuracy": active["accuracy"],
        "macro_f1": active["macro_f1"],
        "weighted_f1": active["weighted_f1"],
        "confusion_matrix": active["confusion_matrix"],
        "classification_report": active["classification_report"],
        "num_classes": len(classes),
        "classes": classes,
        "vocab_size": len(vectorizer.vocabulary_),
        "train_size": int(len(y_train)),
        "test_size": int(len(y_test)),
        "cv_folds": cv_folds,
        "stress_keep_fraction": STRESS_KEEP,
        "models": per_model,
    }
    with open(os.path.join(model_dir, "model_metrics.json"), "w") as f:
        json.dump(metrics_payload, f, indent=2)

    log(f"[OK] Saved {len(per_model)} models to '{model_dir}/'. Best by CV: {best_name}.")
    return per_model, vectorizer, label_encoder, metrics_payload


if __name__ == "__main__":
    train()
