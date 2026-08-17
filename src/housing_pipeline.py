"""Reproducible data-mining pipeline for California housing prices."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import RegressorMixin
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

TARGET = "median_house_value"
RANDOM_STATE = 42
EXPECTED_COLUMNS = {
    "longitude",
    "latitude",
    "housing_median_age",
    "total_rooms",
    "total_bedrooms",
    "population",
    "households",
    "median_income",
    TARGET,
    "ocean_proximity",
}
OUTLIER_COLUMNS = [
    "housing_median_age",
    "total_rooms",
    "total_bedrooms",
    "population",
    "households",
    "median_income",
]


def load_data(path: Path) -> pd.DataFrame:
    """Load and validate the expected California housing CSV."""
    frame = pd.read_csv(path)
    missing_columns = EXPECTED_COLUMNS.difference(frame.columns)
    if missing_columns:
        names = ", ".join(sorted(missing_columns))
        raise ValueError(f"Missing required columns: {names}")
    if frame.empty:
        raise ValueError("The input dataset is empty.")
    return frame


def iqr_outlier_mask(frame: pd.DataFrame) -> pd.Series:
    """Flag rows outside 1.5 IQR for at least one selected numeric feature."""
    values = frame[OUTLIER_COLUMNS]
    first_quartile = values.quantile(0.25)
    third_quartile = values.quantile(0.75)
    iqr = third_quartile - first_quartile
    lower_bounds = first_quartile - 1.5 * iqr
    upper_bounds = third_quartile + 1.5 * iqr
    return ((values < lower_bounds) | (values > upper_bounds)).any(axis=1)


def build_preprocessor(features: pd.DataFrame) -> ColumnTransformer:
    """Build preprocessing fitted only inside each model pipeline."""
    categorical_columns = features.select_dtypes(exclude=np.number).columns.tolist()
    numeric_columns = features.select_dtypes(include=np.number).columns.tolist()

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "one_hot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_columns),
            ("categorical", categorical_pipeline, categorical_columns),
        ]
    )


def candidate_models() -> dict[str, RegressorMixin]:
    """Return the five algorithms compared in the academic project."""
    return {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(max_depth=20, random_state=RANDOM_STATE),
        "Random Forest": RandomForestRegressor(
            n_estimators=80,
            min_samples_leaf=2,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingRegressor(random_state=RANDOM_STATE),
        "Support Vector Regression": TransformedTargetRegressor(
            regressor=SVR(C=10.0, epsilon=0.1),
            transformer=StandardScaler(),
        ),
    }


def regression_metrics(y_true: pd.Series, predictions: np.ndarray) -> dict[str, float]:
    """Compute the three metrics used to compare models."""
    return {
        "RMSE": float(np.sqrt(mean_squared_error(y_true, predictions))),
        "MAE": float(mean_absolute_error(y_true, predictions)),
        "R2": float(r2_score(y_true, predictions)),
    }


def benchmark_models(
    x_train: pd.DataFrame,
    x_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> tuple[pd.DataFrame, Pipeline]:
    """Train five pipelines and return their test-set metrics and best estimator."""
    rows: list[dict[str, float | str]] = []
    best_pipeline: Pipeline | None = None
    best_rmse = float("inf")

    for name, estimator in candidate_models().items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(x_train)),
                ("model", estimator),
            ]
        )
        pipeline.fit(x_train, y_train)
        predictions = pipeline.predict(x_test)
        metrics = regression_metrics(y_test, predictions)
        rows.append({"Model": name, **metrics})
        if metrics["RMSE"] < best_rmse:
            best_rmse = metrics["RMSE"]
            best_pipeline = pipeline

    if best_pipeline is None:
        raise RuntimeError("No model was trained.")
    results = pd.DataFrame(rows).sort_values("RMSE", ignore_index=True)
    return results, best_pipeline


def tune_random_forest(
    x_train: pd.DataFrame,
    y_train: pd.Series,
) -> GridSearchCV:
    """Tune a deliberately small and auditable Random Forest grid."""
    pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(x_train)),
            (
                "model",
                RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1),
            ),
        ]
    )
    parameter_grid = {
        "model__n_estimators": [100],
        "model__max_depth": [None, 20],
        "model__min_samples_leaf": [1, 2],
    }
    search = GridSearchCV(
        pipeline,
        param_grid=parameter_grid,
        scoring="neg_root_mean_squared_error",
        cv=3,
        n_jobs=-1,
    )
    search.fit(x_train, y_train)
    return search


def save_figures(
    frame: pd.DataFrame,
    metrics: pd.DataFrame,
    y_test: pd.Series,
    predictions: np.ndarray,
    output_dir: Path,
) -> None:
    """Create four compact portfolio figures."""
    figure_dir = output_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    fig, ax = plt.subplots(figsize=(9, 5))
    sns.histplot(frame[TARGET], bins=45, kde=True, ax=ax, color="#2563eb")
    ax.set(title="Distribution of median house values", xlabel="Median house value (USD)")
    fig.tight_layout()
    fig.savefig(figure_dir / "target-distribution.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    ordered = metrics.sort_values("RMSE", ascending=True)
    sns.barplot(data=ordered, x="RMSE", y="Model", hue="Model", legend=False, ax=ax)
    ax.set(title="Model comparison on the test set", xlabel="RMSE (USD)", ylabel="")
    fig.tight_layout()
    fig.savefig(figure_dir / "model-comparison.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(y_test, predictions, alpha=0.25, s=12, color="#2563eb")
    bounds = [min(y_test.min(), predictions.min()), max(y_test.max(), predictions.max())]
    ax.plot(bounds, bounds, linestyle="--", color="#111827")
    ax.set(
        title="Tuned Random Forest: predictions vs actual values",
        xlabel="Actual value (USD)",
        ylabel="Predicted value (USD)",
    )
    fig.tight_layout()
    fig.savefig(figure_dir / "predictions-vs-actual.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 7))
    points = ax.scatter(
        frame["longitude"],
        frame["latitude"],
        c=frame[TARGET],
        s=np.maximum(frame["population"] / 200, 2),
        alpha=0.35,
        cmap="viridis",
    )
    fig.colorbar(points, ax=ax, label="Median house value (USD)")
    ax.set(title="California housing values by location", xlabel="Longitude", ylabel="Latitude")
    fig.tight_layout()
    fig.savefig(figure_dir / "housing-value-map.png", dpi=160)
    plt.close(fig)


def serializable_parameters(parameters: dict[str, Any]) -> dict[str, Any]:
    """Remove Pipeline prefixes from parameters before JSON export."""
    return {key.removeprefix("model__"): value for key, value in parameters.items()}


def run_pipeline(input_path: Path, output_dir: Path) -> dict[str, Any]:
    """Run data checks, model comparison, tuning and artifact generation."""
    frame = load_data(input_path)
    outlier_mask = iqr_outlier_mask(frame)

    features = frame.drop(columns=TARGET)
    target = frame[TARGET]
    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.2,
        random_state=RANDOM_STATE,
    )

    base_metrics, _ = benchmark_models(x_train, x_test, y_train, y_test)
    search = tune_random_forest(x_train, y_train)
    tuned_predictions = search.best_estimator_.predict(x_test)
    tuned_metrics = regression_metrics(y_test, tuned_predictions)

    all_metrics = pd.concat(
        [
            base_metrics,
            pd.DataFrame([{"Model": "Tuned Random Forest", **tuned_metrics}]),
        ],
        ignore_index=True,
    ).sort_values("RMSE", ignore_index=True)

    output_dir.mkdir(parents=True, exist_ok=True)
    all_metrics.to_csv(output_dir / "metrics.csv", index=False, float_format="%.4f")
    save_figures(frame, all_metrics, y_test, tuned_predictions, output_dir)

    best_base = base_metrics.iloc[0]
    summary = {
        "dataset": {
            "rows": int(len(frame)),
            "features": int(features.shape[1]),
            "missing_values": int(frame.isna().sum().sum()),
            "duplicate_rows": int(frame.duplicated().sum()),
            "iqr_flagged_rows": int(outlier_mask.sum()),
            "iqr_flagged_share": float(outlier_mask.mean()),
            "outlier_decision": "retained",
        },
        "evaluation": {
            "random_state": RANDOM_STATE,
            "test_rows": int(len(x_test)),
            "base_models_compared": int(len(base_metrics)),
            "best_base_model": str(best_base["Model"]),
            "best_base_rmse": float(best_base["RMSE"]),
            "best_base_r2": float(best_base["R2"]),
        },
        "tuned_random_forest": {
            "best_parameters": serializable_parameters(search.best_params_),
            **{key.lower(): value for key, value in tuned_metrics.items()},
        },
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/housing.csv"),
        help="Path to housing.csv (default: data/housing.csv)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports"),
        help="Directory for metrics, summary and figures (default: reports)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    result = run_pipeline(arguments.input, arguments.output)
    print(json.dumps(result, indent=2, ensure_ascii=False))
