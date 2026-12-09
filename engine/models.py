"""
Model training, validation and selection. No UI code.
Pre-processing lives INSIDE each pipeline so cross-validation never leaks
information from test folds into training.
"""

import warnings

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import (
    RepeatedStratifiedKFold,
    StratifiedGroupKFold,
    StratifiedKFold,
    cross_val_predict,
    cross_val_score,
    cross_validate,
    train_test_split,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from . import config as C

warnings.filterwarnings("ignore")


def build_preprocessor(numeric, categorical) -> ColumnTransformer:
    numeric, categorical = list(numeric), list(categorical)
    core_cat = [c for c in categorical if c in C.CORE_CATEGORICAL]
    extra_cat = [c for c in categorical if c not in C.CORE_CATEGORICAL]

    steps = [
        (
            "num",
            Pipeline(
                [
                    ("impute", SimpleImputer(strategy="median")),
                    ("scale", StandardScaler()),
                ]
            ),
            numeric,
        ),
        ("cat", OneHotEncoder(handle_unknown="ignore"), core_cat),
    ]
    if extra_cat:
        # Rare cities / categories are pooled together so the model never memorises them.
        steps.append(
            (
                "cat_extra",
                OneHotEncoder(
                    handle_unknown="infrequent_if_exist",
                    min_frequency=C.RARE_CATEGORY_MIN_COUNT,
                ),
                extra_cat,
            )
        )
    return ColumnTransformer(steps)


def model_zoo() -> dict:
    """Candidate models. Conservative, fixed hyper-parameters on purpose."""
    rs = C.RANDOM_STATE
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=rs
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=3, min_samples_leaf=3, class_weight="balanced", random_state=rs
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=150, max_depth=4, min_samples_leaf=3,
            class_weight="balanced", random_state=rs,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=100, learning_rate=0.05, max_depth=2, random_state=rs
        ),
        "K-Nearest Neighbours": KNeighborsClassifier(n_neighbors=7),
    }


def make_estimator(model_name: str, numeric, categorical) -> Pipeline:
    if model_name == C.BASELINE_NAME:
        model = DummyClassifier(strategy="most_frequent")
    else:
        model = model_zoo()[model_name]
    return Pipeline([("prep", build_preprocessor(numeric, categorical)), ("model", model)])


def split_holdout(X, y):
    return train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=C.RANDOM_STATE
    )


def evaluate_models(X: pd.DataFrame, y: pd.Series, numeric, categorical) -> pd.DataFrame:
    """Train + validate every candidate model (and the naive baseline)."""
    X_train, X_test, y_train, y_test = split_holdout(X, y)
    cv = RepeatedStratifiedKFold(
        n_splits=C.CV_SPLITS, n_repeats=C.CV_REPEATS, random_state=C.RANDOM_STATE
    )
    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
    }

    rows = []
    for name in [C.BASELINE_NAME] + list(model_zoo().keys()):
        fitted = make_estimator(name, numeric, categorical).fit(X_train, y_train)
        scores = cross_validate(
            make_estimator(name, numeric, categorical), X, y, cv=cv, scoring=scoring
        )
        rows.append(
            {
                "Model": name,
                "Train accuracy": accuracy_score(y_train, fitted.predict(X_train)),
                "Hold-out accuracy": accuracy_score(y_test, fitted.predict(X_test)),
                "CV accuracy": float(np.mean(scores["test_accuracy"])),
                "CV accuracy SD": float(np.std(scores["test_accuracy"])),
                "CV precision": float(np.mean(scores["test_precision"])),
                "CV recall": float(np.mean(scores["test_recall"])),
                "CV F1": float(np.mean(scores["test_f1"])),
                "CV ROC-AUC": float(np.mean(scores["test_roc_auc"])),
            }
        )
    return pd.DataFrame(rows)


def select_model(eval_table: pd.DataFrame, prefer: str = "simplest") -> dict:
    """
    prefer="simplest" (default): one-standard-error rule. Among models statistically tied
    with the best one, choose the simplest (easier to explain, less likely to overfit).
    prefer="highest": simply take the model with the highest cross-validated accuracy.
    """
    model_only = eval_table[eval_table["Model"] != C.BASELINE_NAME]
    top = model_only.sort_values(["CV accuracy", "CV ROC-AUC"], ascending=False).iloc[0]
    one_se = float(top["CV accuracy SD"]) / np.sqrt(C.CV_SPLITS * C.CV_REPEATS)
    tied = model_only.loc[
        model_only["CV accuracy"] >= top["CV accuracy"] - one_se, "Model"
    ].tolist()
    if prefer == "highest":
        selected = top["Model"]
    else:
        selected = next(m for m in C.SIMPLICITY_ORDER if m in tied)

    indexed = eval_table.set_index("Model")
    return {
        "selected": selected,
        "prefer": prefer,
        "best_mean_model": top["Model"],
        "best_mean_accuracy": float(top["CV accuracy"]),
        "tied": tied,
        "one_se": one_se,
        "baseline_accuracy": float(indexed.loc[C.BASELINE_NAME, "CV accuracy"]),
        "selected_row": indexed.loc[selected],
        "model_names": model_only["Model"].tolist(),
    }


def inspect_model(X, y, groups, model_name: str, numeric, categorical) -> dict:
    """Everything shown for one model: hold-out output, confusion matrix, importance."""
    X_train, X_test, y_train, y_test = split_holdout(X, y)

    # hold-out predictions (records never used for training)
    fitted = make_estimator(model_name, numeric, categorical).fit(X_train, y_train)
    holdout = X_test.copy()
    holdout["Actual"] = y_test.map(C.TARGET_LABELS)
    holdout["Predicted"] = pd.Series(fitted.predict(X_test), index=X_test.index).map(
        C.TARGET_LABELS
    )
    holdout["P(high value)"] = fitted.predict_proba(X_test)[:, 1]
    holdout["Correct"] = holdout["Actual"] == holdout["Predicted"]

    # out-of-fold predictions: every record predicted by a model that never saw it
    oof_pred = cross_val_predict(
        make_estimator(model_name, numeric, categorical), X, y,
        cv=StratifiedKFold(n_splits=C.CV_SPLITS, shuffle=True, random_state=C.RANDOM_STATE),
    )
    cm = confusion_matrix(y, oof_pred, labels=[0, 1])
    report = pd.DataFrame(
        classification_report(
            y, oof_pred, labels=[0, 1],
            target_names=["Standard value", "High value"],
            output_dict=True, zero_division=0,
        )
    ).T.loc[["Standard value", "High value"], ["precision", "recall", "f1-score", "support"]]

    # stricter check: the same Customer ID never in both train and test
    try:
        group_scores = cross_val_score(
            make_estimator(model_name, numeric, categorical), X, y,
            cv=StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=C.RANDOM_STATE),
            groups=groups, scoring="accuracy",
        )
        group_accuracy = float(np.mean(group_scores))
    except ValueError:
        group_accuracy = np.nan

    # permutation importance, averaged over out-of-fold test sets
    importances = []
    small = len(X) < 150
    perm_cv = RepeatedStratifiedKFold(
        n_splits=C.CV_SPLITS, n_repeats=3 if small else 1, random_state=C.RANDOM_STATE
    )
    for train_idx, test_idx in perm_cv.split(X, y):
        est = make_estimator(model_name, numeric, categorical).fit(
            X.iloc[train_idx], y.iloc[train_idx]
        )
        result = permutation_importance(
            est, X.iloc[test_idx], y.iloc[test_idx],
            scoring="accuracy", n_repeats=10 if small else 5, random_state=C.RANDOM_STATE,
        )
        importances.append(result.importances_mean)
    importance = (
        pd.DataFrame({"Feature": X.columns, "Accuracy drop": np.mean(importances, axis=0)})
        .sort_values("Accuracy drop", ascending=True)
        .reset_index(drop=True)
    )

    return {
        "holdout": holdout,
        "confusion": cm,
        "report": report,
        "group_accuracy": group_accuracy,
        "importance": importance,
    }


def fit_final_model(X, y, model_name: str, numeric, categorical) -> Pipeline:
    """Final model, refit on ALL records after validation; used by the live predictor."""
    return make_estimator(model_name, numeric, categorical).fit(X, y)


def target_experiment(X: pd.DataFrame, candidates: pd.DataFrame, numeric, categorical) -> pd.DataFrame:
    """
    Evidence for the target definition: for each candidate target, compare a
    Random Forest against the naive majority-class baseline.
    """
    cv = RepeatedStratifiedKFold(n_splits=C.CV_SPLITS, n_repeats=2, random_state=C.RANDOM_STATE)
    rows = []
    for name in candidates.columns:
        target = candidates[name].astype(int)
        positive_rate = float(target.mean())
        baseline = max(positive_rate, 1 - positive_rate)
        estimator = Pipeline(
            [
                ("prep", build_preprocessor(numeric, categorical)),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=100, max_depth=4, min_samples_leaf=3,
                        class_weight="balanced", random_state=C.RANDOM_STATE,
                    ),
                ),
            ]
        )
        score = float(np.mean(cross_val_score(estimator, X, target, cv=cv, scoring="accuracy")))
        rows.append(
            {
                "Candidate target": name,
                "Positive rate": positive_rate,
                "Naive baseline accuracy": baseline,
                "Random Forest CV accuracy": score,
                "Lift over baseline": score - baseline,
            }
        )

    result = pd.DataFrame(rows)
    eligible = result["Naive baseline accuracy"] < 0.85
    best_lift = result.loc[eligible, "Lift over baseline"].max()

    verdicts = []
    for _, row in result.iterrows():
        if row["Naive baseline accuracy"] >= 0.85:
            verdicts.append(
                "Rejected: classes too imbalanced, a naive guess already scores "
                f"{row['Naive baseline accuracy'] * 100:.0f}%"
            )
        elif row["Lift over baseline"] >= best_lift:
            verdicts.append("Selected: balanced and the most learnable")
        else:
            verdicts.append(
                f"Rejected: weak signal ({row['Lift over baseline'] * 100:+.0f} pts "
                f"vs {best_lift * 100:+.0f} pts for the selected target)"
            )
    result["Verdict"] = verdicts
    return result
