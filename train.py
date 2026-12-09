"""Train and evaluate a heart disease classification pipeline."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    ConfusionMatrixDisplay, precision_score, recall_score, f1_score,
    roc_auc_score, RocCurveDisplay
)
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC


ROOT = Path(__file__).resolve().parents[1]
TARGET_CANDIDATES = ["target", "HeartDisease", "heart_disease", "output", "num", "diagnosis"]


def find_target_column(frame: pd.DataFrame, requested: str | None) -> str:
    if requested:
        if requested not in frame.columns:
            raise ValueError(f"Target column '{requested}' not found. Available columns: {list(frame.columns)}")
        return requested
    normalized = {str(c).strip().lower(): c for c in frame.columns}
    for candidate in TARGET_CANDIDATES:
        if candidate.lower() in normalized:
            return normalized[candidate.lower()]
    raise ValueError(
        "Could not identify the target column. Pass it explicitly with "
        "--target-column YOUR_COLUMN. Available columns: " + ", ".join(map(str, frame.columns))
    )


def make_pipeline(X: pd.DataFrame) -> Pipeline:
    numeric_features = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_features = [c for c in X.columns if c not in numeric_features]

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    transformers = []
    if numeric_features:
        transformers.append(("numeric", numeric_pipeline, numeric_features))
    if categorical_features:
        transformers.append(("categorical", categorical_pipeline, categorical_features))

    preprocessor = ColumnTransformer(transformers=transformers)
    return Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", SVC(probability=True, class_weight="balanced", random_state=42)),
    ])


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a heart disease prediction model.")
    parser.add_argument("--data", default="data/heart.csv", help="Path to input CSV.")
    parser.add_argument("--target-column", default=None, help="Target column name (auto-detected if omitted).")
    parser.add_argument("--test-size", type=float, default=0.2, help="Fraction reserved for testing.")
    args = parser.parse_args()

    data_path = Path(args.data)
    if not data_path.is_absolute():
        data_path = ROOT / data_path
    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {data_path}\nDownload the Heart Disease UCI CSV and save it as data/heart.csv."
        )

    df = pd.read_csv(data_path)
    df.columns = [str(c).strip() for c in df.columns]
    df = df.drop_duplicates().dropna(axis=0, how="all")
    target_column = find_target_column(df, args.target_column)

    y = df[target_column]
    X = df.drop(columns=[target_column])
    valid = y.notna()
    X, y = X.loc[valid].copy(), y.loc[valid].copy()

    # The common Cleveland UCI target is 0/1; some variants use 0-4.
    # Convert non-zero values to the positive class for binary prediction.
    if y.nunique() > 2:
        y = (pd.to_numeric(y, errors="coerce") > 0).astype(int)
    if y.nunique() != 2:
        raise ValueError(f"Expected a binary target after processing; found classes: {list(y.unique())}")

    # Convert numeric-looking text columns to numbers when possible.
    for col in X.columns:
        converted = pd.to_numeric(X[col], errors="coerce")
        if converted.notna().sum() >= max(1, int(0.8 * X[col].notna().sum())):
            X[col] = converted

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=42, stratify=y
    )

    pipeline = make_pipeline(X_train)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    param_grid = {
        "classifier__C": [0.1, 1, 10],
        "classifier__gamma": ["scale", 0.01, 0.1],
        "classifier__kernel": ["rbf"],
    }

    print("Running 5-fold cross-validation...")
    cv_scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="accuracy", n_jobs=-1)
    print(f"Cross-validation accuracy: {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")

    print("Running GridSearchCV for SVM...")
    search = GridSearchCV(pipeline, param_grid, cv=cv, scoring="accuracy", n_jobs=-1, refit=True)
    search.fit(X_train, y_train)
    best_model = search.best_estimator_

    predictions = best_model.predict(X_test)
    labels = list(best_model.named_steps["classifier"].classes_)
    positive_label = labels[-1]
    metrics = {
        "target_column": target_column,
        "rows_after_cleaning": int(len(df)),
        "features": list(X.columns),
        "best_parameters": search.best_params_,
        "cross_validation_accuracy_mean": float(cv_scores.mean()),
        "cross_validation_accuracy_std": float(cv_scores.std()),
        "test_accuracy": float(accuracy_score(y_test, predictions)),
        "test_precision": float(precision_score(y_test, predictions, pos_label=positive_label, zero_division=0)),
        "test_recall": float(recall_score(y_test, predictions, pos_label=positive_label, zero_division=0)),
        "test_f1_score": float(f1_score(y_test, predictions, pos_label=positive_label, zero_division=0)),
        "classification_report": classification_report(y_test, predictions, output_dict=True, zero_division=0),
    }

    probabilities = best_model.predict_proba(X_test)[:, labels.index(positive_label)]
    if y_test.nunique() == 2:
        metrics["test_roc_auc"] = float(roc_auc_score(y_test, probabilities))

    model_dir = ROOT / "models"
    report_dir = ROOT / "reports"
    model_dir.mkdir(exist_ok=True)
    report_dir.mkdir(exist_ok=True)
    joblib.dump(best_model, model_dir / "heart_disease_model.joblib")

    with open(report_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    cm = confusion_matrix(y_test, predictions, labels=labels)
    ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels).plot(cmap="Blues", values_format="d")
    plt.title("Heart Disease Prediction - Confusion Matrix")
    plt.tight_layout()
    plt.savefig(report_dir / "confusion_matrix.png", dpi=160)
    plt.close()

    RocCurveDisplay.from_predictions(y_test, probabilities, pos_label=positive_label)
    plt.title("Heart Disease Prediction - ROC Curve")
    plt.tight_layout()
    plt.savefig(report_dir / "roc_curve.png", dpi=160)
    plt.close()

    print("\nTest-set results")
    print(f"Accuracy : {metrics['test_accuracy']:.3f}")
    print(f"Precision: {metrics['test_precision']:.3f}")
    print(f"Recall   : {metrics['test_recall']:.3f}")
    print(f"F1-score : {metrics['test_f1_score']:.3f}")
    if "test_roc_auc" in metrics:
        print(f"ROC-AUC  : {metrics['test_roc_auc']:.3f}")
    print("\nSaved model: models/heart_disease_model.joblib")
    print("Saved metrics and plots in reports/")


if __name__ == "__main__":
    main()
