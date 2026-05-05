from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import balanced_accuracy_score, f1_score
import pandas as pd

from src.data import FEATURE_COLS


def tune_classification_threshold(rf_clf, X_test, y_test):
    proba = rf_clf.predict_proba(X_test)[:, 1]

    threshold_results = []
    for threshold in [round(x, 2) for x in pd.Series(range(20, 81, 5)) / 100]:
        pred_threshold = (proba >= threshold).astype(int)
        threshold_results.append({
            "threshold": threshold,
            "balanced_accuracy": balanced_accuracy_score(y_test, pred_threshold),
            "f1": f1_score(y_test, pred_threshold),
        })

    threshold_df = pd.DataFrame(threshold_results)
    best_threshold = threshold_df.sort_values(
        ["balanced_accuracy", "f1"],
        ascending=False
    ).iloc[0]["threshold"]

    return float(best_threshold), threshold_df


def train_models(df, tune_threshold=True):
    df_encoded = pd.get_dummies(df, columns=["context"])

    X = df_encoded.reindex(columns=FEATURE_COLS, fill_value=0)

    # income model
    y_income = df_encoded["actual_income"]
    X_train_income, _, y_train_income, _ = train_test_split(
        X, y_income, test_size=0.2, random_state=42
    )

    rf_reg = RandomForestRegressor(n_estimators=100, random_state=42)
    rf_reg.fit(X_train_income, y_train_income)

    # savings model
    y_savings = df_encoded["savings"]
    X_train_save, _, y_train_save, _ = train_test_split(
        X, y_savings, test_size=0.2, random_state=42
    )

    rf_save = RandomForestRegressor(n_estimators=200, random_state=42)
    rf_save.fit(X_train_save, y_train_save)

    # lying classifier
    y_clf = df_encoded["is_lying"]
    X_train_clf, X_test_clf, y_train_clf, y_test_clf = train_test_split(
        X, y_clf, test_size=0.2, random_state=42, stratify=y_clf
    )

    rf_clf = RandomForestClassifier(
        n_estimators=300,
        min_samples_leaf=5,
        random_state=42,
        class_weight="balanced_subsample"
    )
    rf_clf.fit(X_train_clf, y_train_clf)

    if not tune_threshold:
        return rf_reg, rf_save, rf_clf

    best_threshold, threshold_df = tune_classification_threshold(
        rf_clf, X_test_clf, y_test_clf
    )

    return rf_reg, rf_save, rf_clf, best_threshold, threshold_df
