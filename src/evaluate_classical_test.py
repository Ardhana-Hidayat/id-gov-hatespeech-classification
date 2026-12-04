"""Final one-shot evaluation of the classical models on the sealed test set.

The test set is used exactly once here, after model selection and threshold
policy were fixed on the validation set. Results are written to results/.
"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"
TEXT_COL = "text_clean_lexical"
STYLE_FEATURES = [
    "char_length",
    "word_count",
    "caps_ratio",
    "exclamation_count",
    "user_mention_count",
    "abusive_lexicon_count",
]


def metrics(y_true, y_pred, y_prob):
    cm = confusion_matrix(y_true, y_pred)
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro")), 4),
        "precision_hs": round(float(precision_score(y_true, y_pred)), 4),
        "recall_hs": round(float(recall_score(y_true, y_pred)), 4),
        "f1_hs": round(float(f1_score(y_true, y_pred)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "confusion_matrix": {
            "tn": int(cm[0, 0]),
            "fp": int(cm[0, 1]),
            "fn": int(cm[1, 0]),
            "tp": int(cm[1, 1]),
        },
    }


def main():
    train_df = pd.read_csv(DATA_DIR / "train.csv", keep_default_na=False)
    val_df = pd.read_csv(DATA_DIR / "val.csv", keep_default_na=False)
    test_df = pd.read_csv(DATA_DIR / "test.csv", keep_default_na=False)

    X_train, y_train = train_df[TEXT_COL], train_df["HS"].values
    X_val, y_val = val_df[TEXT_COL], val_df["HS"].values
    X_test, y_test = test_df[TEXT_COL], test_df["HS"].values

    summary = {}

    # ---------------------------------------------------------------- baseline
    t0 = time.perf_counter()
    baseline = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    max_features=10000,
                    min_df=2,
                    sublinear_tf=True,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    C=2.0,
                    class_weight="balanced",
                    solver="lbfgs",
                    max_iter=1000,
                    random_state=SEED,
                ),
            ),
        ]
    )
    baseline.fit(X_train, y_train)
    train_seconds = time.perf_counter() - t0

    val_prob = baseline.predict_proba(X_val)[:, 1]
    t_infer = time.perf_counter()
    test_prob = baseline.predict_proba(X_test)[:, 1]
    infer_seconds = time.perf_counter() - t_infer
    val_pred = (val_prob >= 0.5).astype(int)
    test_pred = (test_prob >= 0.5).astype(int)

    summary["baseline"] = {
        "model_name": "Baseline: Logistic Regression + TF-IDF (tuned, tau=0.50)",
        "train_seconds": round(train_seconds, 2),
        "inference_seconds_1952": round(infer_seconds, 4),
        "val": metrics(y_val, val_pred, val_prob),
        "test": metrics(y_test, test_pred, test_prob),
    }
    _dump_predictions(test_df, test_prob, "baseline_test_predictions.csv")

    # ---------------------------------------------------------------- advanced
    t0 = time.perf_counter()
    tfidf = TfidfVectorizer(
        ngram_range=(1, 2), max_features=5000, min_df=2, sublinear_tf=True
    )
    X_train_tfidf = tfidf.fit_transform(X_train)
    X_val_tfidf = tfidf.transform(X_val)
    X_test_tfidf = tfidf.transform(X_test)

    svd = TruncatedSVD(n_components=200, random_state=SEED)
    X_train_svd = svd.fit_transform(X_train_tfidf)
    X_val_svd = svd.transform(X_val_tfidf)
    X_test_svd = svd.transform(X_test_tfidf)

    style_scaler = StandardScaler()
    X_train_style = style_scaler.fit_transform(train_df[STYLE_FEATURES].values)
    X_val_style = style_scaler.transform(val_df[STYLE_FEATURES].values)
    X_test_style = style_scaler.transform(test_df[STYLE_FEATURES].values)

    fused_scaler = StandardScaler()
    X_train_fused = fused_scaler.fit_transform(
        np.hstack([X_train_svd, X_train_style])
    )
    X_val_fused = fused_scaler.transform(np.hstack([X_val_svd, X_val_style]))
    X_test_fused = fused_scaler.transform(np.hstack([X_test_svd, X_test_style]))

    xgb = XGBClassifier(
        n_estimators=500,
        max_depth=8,
        learning_rate=0.03,
        min_child_weight=1,
        subsample=0.9,
        colsample_bytree=0.8,
        reg_alpha=0.0,
        reg_lambda=2.0,
        scale_pos_weight=5257 / 3848,
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        early_stopping_rounds=20,
        random_state=SEED,
        n_jobs=-1,
    )
    xgb.fit(
        X_train_fused,
        y_train,
        eval_set=[(X_train_fused, y_train), (X_val_fused, y_val)],
        verbose=False,
    )
    train_seconds = time.perf_counter() - t0

    val_prob = xgb.predict_proba(X_val_fused)[:, 1]
    t_infer = time.perf_counter()
    test_prob = xgb.predict_proba(X_test_fused)[:, 1]
    infer_seconds = time.perf_counter() - t_infer
    val_pred = (val_prob >= 0.5).astype(int)
    test_pred = (test_prob >= 0.5).astype(int)

    summary["advanced"] = {
        "model_name": "Advanced: XGBoost + SVD(200) + Style (tuned, tau=0.50)",
        "train_seconds": round(train_seconds, 2),
        "inference_seconds_1952": round(infer_seconds, 4),
        "best_iteration": int(xgb.best_iteration),
        "val": metrics(y_val, val_pred, val_prob),
        "test": metrics(y_test, test_pred, test_prob),
    }
    _dump_predictions(test_df, test_prob, "advanced_test_predictions.csv")

    # ------------------------------------------------------------- thresholding
    # Operating points fixed from validation (tau=0.60 baseline, 0.55 advanced).
    for name, tau in [("baseline", 0.60), ("advanced", 0.55)]:
        if name == "baseline":
            prob = summary["baseline"]["test"]
            test_prob_local = baseline.predict_proba(X_test)[:, 1]
        else:
            test_prob_local = xgb.predict_proba(X_test_fused)[:, 1]
        pred = (test_prob_local >= tau).astype(int)
        summary[name][f"test_tau_{tau:.2f}"] = metrics(y_test, pred, test_prob_local)

    out = RESULTS_DIR / "final_test_metrics_classical.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    print(f"\nSaved: {out}")


def _dump_predictions(df, prob, filename):
    cols = ["Tweet", "HS", "is_gov"]
    out = df[cols].copy()
    out["prob_hs"] = prob
    out["pred_hs"] = (prob >= 0.5).astype(int)
    out.to_csv(RESULTS_DIR / filename, index=False, encoding="utf-8")


if __name__ == "__main__":
    main()
