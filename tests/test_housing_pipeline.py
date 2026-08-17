import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from housing_pipeline import (  # noqa: E402
    EXPECTED_COLUMNS,
    build_preprocessor,
    iqr_outlier_mask,
    regression_metrics,
)


class HousingPipelineTests(unittest.TestCase):
    def test_expected_schema_contains_target(self) -> None:
        self.assertIn("median_house_value", EXPECTED_COLUMNS)
        self.assertEqual(len(EXPECTED_COLUMNS), 10)

    def test_iqr_mask_preserves_original_indices(self) -> None:
        frame = pd.DataFrame(
            {
                "housing_median_age": [10, 11, 12, 13, 100],
                "total_rooms": [100, 110, 120, 130, 5000],
                "total_bedrooms": [20, 22, 24, 26, 1000],
                "population": [50, 55, 60, 65, 2500],
                "households": [18, 20, 22, 24, 900],
                "median_income": [2.0, 2.1, 2.2, 2.3, 15.0],
            },
            index=[10, 20, 30, 40, 50],
        )
        mask = iqr_outlier_mask(frame)
        self.assertEqual(mask.index.tolist(), [10, 20, 30, 40, 50])
        self.assertEqual(mask[mask].index.tolist(), [50])

    def test_preprocessor_handles_missing_and_categorical_values(self) -> None:
        features = pd.DataFrame(
            {
                "longitude": [-122.0, -121.0, -120.0],
                "total_bedrooms": [10.0, np.nan, 30.0],
                "ocean_proximity": ["INLAND", "NEAR BAY", "INLAND"],
            }
        )
        transformed = build_preprocessor(features).fit_transform(features)
        self.assertEqual(transformed.shape[0], 3)
        self.assertFalse(np.isnan(transformed).any())

    def test_regression_metrics_are_consistent(self) -> None:
        observed = pd.Series([100.0, 200.0, 300.0])
        predicted = np.array([100.0, 220.0, 280.0])
        metrics = regression_metrics(observed, predicted)
        self.assertAlmostEqual(metrics["MAE"], 40 / 3)
        self.assertGreater(metrics["R2"], 0.9)


if __name__ == "__main__":
    unittest.main()

