from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from lightgbm import LGBMClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

from main import RANDOM_STATE, build_pipeline, load_ai4i_dataset


OUTPUT_DIR = Path("outputs")
LIGHTGBM_THRESHOLD = 0.7400
NN_THRESHOLD = 0.4899

LIGHTGBM_PARAMS = {
    "class_weight": "balanced",
    "colsample_bytree": 0.8,
    "learning_rate": 0.05,
    "min_child_samples": 10,
    "n_estimators": 300,
    "num_leaves": 15,
    "subsample": 0.8,
    "random_state": RANDOM_STATE,
    "n_jobs": 1,
    "verbose": -1,
}

NN_PARAMS = {
    "hidden_layer_sizes": (128, 64),
    "alpha": 0.01,
    "batch_size": 64,
    "learning_rate_init": 0.0005,
    "activation": "relu",
    "solver": "adam",
    "max_iter": 800,
    "early_stopping": True,
    "validation_fraction": 0.15,
    "random_state": RANDOM_STATE,
}


def prepare_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    df = load_ai4i_dataset()

    target_col = "Machine failure"
    leakage_cols = ["TWF", "HDF", "PWF", "OSF", "RNF"]
    unused_cols = ["UDI", "Product ID"]

    X = df.drop(columns=[target_col, *leakage_cols, *unused_cols])
    y = df[target_col]

    return train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y,
    )


def evaluate_with_threshold(name: str, pipeline, X_test, y_test, threshold: float) -> dict:
    y_proba = pipeline.predict_proba(X_test)[:, 1]
    y_pred = (y_proba >= threshold).astype(int)

    return {
        "model": name,
        "threshold": threshold,
        "f1": f1_score(y_test, y_pred),
        "auroc": roc_auc_score(y_test, y_proba),
    }


def get_transformed_feature_names(pipeline) -> np.ndarray:
    preprocessor = pipeline.named_steps["preprocessor"]
    return preprocessor.get_feature_names_out()


def save_bar_plot(
    values: np.ndarray,
    labels: np.ndarray,
    title: str,
    xlabel: str,
    output_path: Path,
    top_n: int = 20,
) -> None:
    order = np.argsort(values)[-top_n:]
    plt.figure(figsize=(10, 6))
    plt.barh(labels[order], values[order])
    plt.title(title)
    plt.xlabel(xlabel)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def save_lightgbm_feature_importance(lightgbm_pipeline) -> pd.DataFrame:
    model = lightgbm_pipeline.named_steps["model"]
    feature_names = get_transformed_feature_names(lightgbm_pipeline)

    importance_df = pd.DataFrame(
        {
            "feature": feature_names,
            "split_importance": model.booster_.feature_importance(importance_type="split"),
            "gain_importance": model.booster_.feature_importance(importance_type="gain"),
        }
    ).sort_values("gain_importance", ascending=False)

    importance_df.to_csv(OUTPUT_DIR / "lightgbm_feature_importance.csv", index=False)

    save_bar_plot(
        values=importance_df["gain_importance"].to_numpy(),
        labels=importance_df["feature"].to_numpy(),
        title="LightGBM Feature Importance (Gain)",
        xlabel="Gain importance",
        output_path=OUTPUT_DIR / "lightgbm_feature_importance_gain.png",
    )

    return importance_df


def save_lightgbm_shap_plots(lightgbm_pipeline, X_test: pd.DataFrame) -> pd.DataFrame:
    preprocessor = lightgbm_pipeline.named_steps["preprocessor"]
    model = lightgbm_pipeline.named_steps["model"]
    feature_names = get_transformed_feature_names(lightgbm_pipeline)

    X_test_transformed = preprocessor.transform(X_test)
    X_test_transformed = pd.DataFrame(X_test_transformed, columns=feature_names)

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test_transformed)
    if isinstance(shap_values, list):
        shap_values = shap_values[1]

    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    shap_df = pd.DataFrame(
        {
            "feature": feature_names,
            "mean_abs_shap": mean_abs_shap,
        }
    ).sort_values("mean_abs_shap", ascending=False)
    shap_df.to_csv(OUTPUT_DIR / "lightgbm_shap_importance.csv", index=False)

    shap.summary_plot(
        shap_values,
        X_test_transformed,
        plot_type="bar",
        show=False,
        max_display=20,
    )
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "lightgbm_shap_bar.png", dpi=200, bbox_inches="tight")
    plt.close()

    shap.summary_plot(
        shap_values,
        X_test_transformed,
        show=False,
        max_display=20,
    )
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "lightgbm_shap_summary.png", dpi=200, bbox_inches="tight")
    plt.close()

    return shap_df


def save_nn_permutation_importance(nn_pipeline, X_test, y_test) -> pd.DataFrame:
    def threshold_f1(estimator, X_eval, y_eval) -> float:
        y_proba = estimator.predict_proba(X_eval)[:, 1]
        y_pred = (y_proba >= NN_THRESHOLD).astype(int)
        return f1_score(y_eval, y_pred)

    result = permutation_importance(
        nn_pipeline,
        X_test,
        y_test,
        scoring=threshold_f1,
        n_repeats=20,
        random_state=RANDOM_STATE,
        n_jobs=1,
    )

    importance_df = pd.DataFrame(
        {
            "feature": X_test.columns,
            "importance_mean": result.importances_mean,
            "importance_std": result.importances_std,
        }
    ).sort_values("importance_mean", ascending=False)

    importance_df.to_csv(OUTPUT_DIR / "nn_permutation_importance.csv", index=False)

    save_bar_plot(
        values=importance_df["importance_mean"].to_numpy(),
        labels=importance_df["feature"].to_numpy(),
        title="Neural Network Permutation Importance",
        xlabel="F1 decrease after permutation",
        output_path=OUTPUT_DIR / "nn_permutation_importance.png",
        top_n=len(importance_df),
    )

    return importance_df


def main() -> None:
    warnings.filterwarnings(
        "ignore",
        message="X does not have valid feature names.*",
        category=UserWarning,
    )
    warnings.filterwarnings(
        "ignore",
        message="LightGBM binary classifier with TreeExplainer.*",
        category=UserWarning,
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    X_train, X_test, y_train, y_test = prepare_data()

    lightgbm_pipeline = build_pipeline(
        LGBMClassifier(**LIGHTGBM_PARAMS),
        X_train,
        scale_numeric=False,
    )
    nn_pipeline = build_pipeline(
        MLPClassifier(**NN_PARAMS),
        X_train,
        scale_numeric=True,
    )

    lightgbm_pipeline.fit(X_train, y_train)
    nn_pipeline.fit(X_train, y_train)

    metrics_df = pd.DataFrame(
        [
            evaluate_with_threshold(
                "LightGBM", lightgbm_pipeline, X_test, y_test, LIGHTGBM_THRESHOLD
            ),
            evaluate_with_threshold(
                "NeuralNetwork", nn_pipeline, X_test, y_test, NN_THRESHOLD
            ),
        ]
    )
    metrics_df.to_csv(OUTPUT_DIR / "exp_metrics.csv", index=False)

    lightgbm_importance = save_lightgbm_feature_importance(lightgbm_pipeline)
    lightgbm_shap = save_lightgbm_shap_plots(lightgbm_pipeline, X_test)
    nn_importance = save_nn_permutation_importance(nn_pipeline, X_test, y_test)

    print("Saved experiment outputs to:", OUTPUT_DIR.resolve())
    print()
    print(metrics_df.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print()
    print("Top LightGBM feature importance:")
    print(lightgbm_importance.head(10).to_string(index=False))
    print()
    print("Top LightGBM SHAP importance:")
    print(lightgbm_shap.head(10).to_string(index=False))
    print()
    print("Neural Network permutation importance:")
    print(nn_importance.to_string(index=False))


if __name__ == "__main__":
    main()
