from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.metrics import f1_score, precision_recall_curve, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import ParameterGrid, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00601/ai4i2020.csv"
)
DATA_PATH = Path("data/ai4i2020.csv")
RANDOM_STATE = 42


def load_ai4i_dataset() -> pd.DataFrame:
    """Load the AI4I 2020 Predictive Maintenance dataset from UCI."""
    if DATA_PATH.exists():
        return pd.read_csv(DATA_PATH)

    df = pd.read_csv(DATA_URL)
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(DATA_PATH, index=False)
    return df


def build_preprocessor(X: pd.DataFrame, scale_numeric: bool = False) -> ColumnTransformer:
    categorical_features = ["Type"]
    numeric_features = [col for col in X.columns if col not in categorical_features]
    numeric_transformer = StandardScaler() if scale_numeric else "passthrough"

    return ColumnTransformer(
        transformers=[
            ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_features),
            ("numeric", numeric_transformer, numeric_features),
        ]
    )


def build_pipeline(model: object, X: pd.DataFrame, scale_numeric: bool = False) -> Pipeline:
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(X, scale_numeric=scale_numeric)),
            ("model", model),
        ]
    )


def find_best_threshold(y_true, y_proba) -> tuple[float, float]:
    precision, recall, thresholds = precision_recall_curve(y_true, y_proba)
    f1_scores = 2 * precision * recall / np.maximum(precision + recall, 1e-12)

    best_idx = int(np.nanargmax(f1_scores))
    if best_idx >= len(thresholds):
        return 1.0, float(f1_scores[best_idx])

    return float(thresholds[best_idx]), float(f1_scores[best_idx])


def tune_model(
    name: str,
    base_model: object,
    param_grid: dict,
    X_tune_train,
    X_valid,
    y_tune_train,
    y_valid,
    scale_numeric: bool = False,
) -> dict:
    best_result = None

    for params in ParameterGrid(param_grid):
        model = base_model.set_params(**params)
        pipeline = build_pipeline(model, X_tune_train, scale_numeric=scale_numeric)
        pipeline.fit(X_tune_train, y_tune_train)

        valid_proba = pipeline.predict_proba(X_valid)[:, 1]
        threshold, valid_f1 = find_best_threshold(y_valid, valid_proba)
        valid_auroc = roc_auc_score(y_valid, valid_proba)

        if best_result is None or valid_f1 > best_result["valid_f1"]:
            best_result = {
                "model": name,
                "best_params": params,
                "threshold": threshold,
                "valid_f1": valid_f1,
                "valid_auroc": valid_auroc,
            }

    return best_result


def evaluate_tuned_model(
    name: str,
    base_model: object,
    best_params: dict,
    threshold: float,
    X_train,
    X_test,
    y_train,
    y_test,
    scale_numeric: bool = False,
) -> dict:
    model = base_model.set_params(**best_params)
    pipeline = build_pipeline(model, X_train, scale_numeric=scale_numeric)
    pipeline.fit(X_train, y_train)

    test_proba = pipeline.predict_proba(X_test)[:, 1]
    test_pred = (test_proba >= threshold).astype(int)

    return {
        "model": name,
        "threshold": threshold,
        "test_f1": f1_score(y_test, test_pred),
        "test_auroc": roc_auc_score(y_test, test_proba),
        "best_params": best_params,
    }


def format_params(params: dict) -> str:
    return ", ".join(f"{key}={value}" for key, value in params.items())


def main() -> None:
    warnings.filterwarnings(
        "ignore",
        message="X does not have valid feature names.*",
        category=UserWarning,
    )

    df = load_ai4i_dataset()

    target_col = "Machine failure"
    leakage_cols = ["TWF", "HDF", "PWF", "OSF", "RNF"]
    unused_cols = ["UDI", "Product ID"]

    X = df.drop(columns=[target_col, *leakage_cols, *unused_cols])
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    X_tune_train, X_valid, y_tune_train, y_valid = train_test_split(
        X_train,
        y_train,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y_train,
    )

    positive_count = int(y_train.sum())
    negative_count = int(len(y_train) - positive_count)

    models = {
        "LightGBM": {
            "base_model": LGBMClassifier(
                random_state=RANDOM_STATE,
                n_jobs=1,
                verbose=-1,
            ),
            "param_grid": {
                "n_estimators": [200, 300, 500],
                "learning_rate": [0.03, 0.05, 0.08],
                "num_leaves": [15, 31],
                "min_child_samples": [10, 20, 40],
                "class_weight": ["balanced", None],
                "subsample": [0.8, 1.0],
                "colsample_bytree": [0.8, 1.0],
            },
            "scale_numeric": False,
        },
        "NeuralNetwork": {
            "base_model": MLPClassifier(
                activation="relu",
                solver="adam",
                max_iter=800,
                early_stopping=True,
                validation_fraction=0.15,
                random_state=RANDOM_STATE,
            ),
            "param_grid": {
                "hidden_layer_sizes": [(32,), (64, 32), (128, 64)],
                "alpha": [0.0001, 0.001, 0.01],
                "learning_rate_init": [0.0005, 0.001],
                "batch_size": [64, 128],
            },
            "scale_numeric": True,
        },
    }

    tuned_results = []
    for name, config in models.items():
        print(f"Tuning {name}...", flush=True)
        tuned = tune_model(
            name=name,
            base_model=config["base_model"],
            param_grid=config["param_grid"],
            X_tune_train=X_tune_train,
            X_valid=X_valid,
            y_tune_train=y_tune_train,
            y_valid=y_valid,
            scale_numeric=config["scale_numeric"],
        )
        evaluated = evaluate_tuned_model(
            name=name,
            base_model=config["base_model"],
            best_params=tuned["best_params"],
            threshold=tuned["threshold"],
            X_train=X_train,
            X_test=X_test,
            y_train=y_train,
            y_test=y_test,
            scale_numeric=config["scale_numeric"],
        )
        tuned_results.append({**tuned, **evaluated})

    results_df = pd.DataFrame(
        [
            {
                "model": result["model"],
                "threshold": result["threshold"],
                "valid_f1": result["valid_f1"],
                "valid_auroc": result["valid_auroc"],
                "test_f1": result["test_f1"],
                "test_auroc": result["test_auroc"],
            }
            for result in tuned_results
        ]
    ).sort_values("test_f1", ascending=False)

    print("AI4I 2020 Predictive Maintenance Dataset")
    print(f"Rows: {len(df):,}, Features used: {X.shape[1]}")
    print(f"Train/Test split: {len(X_train):,}/{len(X_test):,} (8:2)")
    print(f"Tuning split inside train: {len(X_tune_train):,}/{len(X_valid):,}")
    print(f"Train target counts: normal={negative_count:,}, failure={positive_count:,}")
    print()
    print(results_df.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print()

    for result in sorted(tuned_results, key=lambda item: item["test_f1"], reverse=True):
        print(f"{result['model']} best params:")
        print(format_params(result["best_params"]))
        print()


if __name__ == "__main__":
    main()
