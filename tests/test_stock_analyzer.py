import unittest

import numpy as np
import pandas as pd

from stock_analyzer import _features_and_labels, analyze_prices


def sample_prices(days: int = 180) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    returns = rng.normal(0.0005, 0.015, days)
    close = 100 * np.cumprod(1 + returns)
    return pd.DataFrame(
        {"Close": close},
        index=pd.date_range("2024-01-01", periods=days, freq="B"),
    )


class StockAnalyzerTests(unittest.TestCase):
    def test_features_use_only_current_and_past_prices(self) -> None:
        prices = sample_prices()
        features, labels = _features_and_labels(prices)

        self.assertTrue(features.index.is_monotonic_increasing)
        self.assertNotIn(prices.index[-1], labels.dropna().index)
        self.assertTrue(labels.loc[prices.index[-1]:].isna().all())

        changed_future = prices.copy()
        changed_future.iloc[-1, changed_future.columns.get_loc("Close")] *= 2
        changed_features, _ = _features_and_labels(changed_future)
        pd.testing.assert_series_equal(features.iloc[-2], changed_features.iloc[-2])

    def test_analysis_returns_holdout_metrics_and_probability(self) -> None:
        result = analyze_prices(sample_prices())

        self.assertGreaterEqual(result.probability_up, 0)
        self.assertLessEqual(result.probability_up, 1)
        self.assertEqual(result.test_samples, 32)
        self.assertGreaterEqual(result.test_accuracy, 0)
        self.assertLessEqual(result.test_accuracy, 1)

    def test_analysis_rejects_short_history(self) -> None:
        with self.assertRaisesRegex(ValueError, "Historique insuffisant"):
            analyze_prices(sample_prices(days=50))


if __name__ == "__main__":
    unittest.main()
