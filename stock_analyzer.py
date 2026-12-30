"""Historical price analysis and next-session direction estimates."""

from dataclasses import dataclass

import pandas as pd
import yfinance as yf
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


FEATURE_COLUMNS = (
    "return_1d",
    "return_5d",
    "return_20d",
    "volatility_5d",
    "volatility_20d",
    "price_to_sma_5d",
    "price_to_sma_20d",
)


@dataclass(frozen=True)
class Analysis:
    prices: pd.DataFrame
    probability_up: float
    test_accuracy: float
    baseline_accuracy: float
    test_samples: int


def download_prices(ticker: str, period: str = "2y") -> pd.DataFrame:
    """Fetch adjusted historical prices and normalize yfinance's column layout."""
    symbol = ticker.strip().upper()
    if not symbol:
        raise ValueError("Saisissez un symbole boursier.")

    prices = yf.download(
        symbol,
        period=period,
        auto_adjust=True,
        progress=False,
        threads=False,
    )
    if prices.empty:
        raise ValueError(f"Aucune donnée trouvée pour le symbole {symbol}.")

    if isinstance(prices.columns, pd.MultiIndex):
        for level in range(prices.columns.nlevels):
            if symbol in prices.columns.get_level_values(level):
                prices = prices.xs(symbol, axis=1, level=level)
                break
        else:
            prices.columns = prices.columns.get_level_values(0)

    prices.columns = [str(column).title() for column in prices.columns]
    if "Close" not in prices.columns:
        raise ValueError("Les données reçues ne contiennent pas le cours de clôture.")
    return prices.sort_index()


def _features_and_labels(prices: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    if "Close" not in prices.columns:
        raise ValueError("Les données doivent contenir une colonne Close.")

    close = pd.to_numeric(prices["Close"], errors="coerce")
    daily_returns = close.pct_change()
    features = pd.DataFrame(
        {
            "return_1d": daily_returns,
            "return_5d": close.pct_change(5),
            "return_20d": close.pct_change(20),
            "volatility_5d": daily_returns.rolling(5).std(),
            "volatility_20d": daily_returns.rolling(20).std(),
            "price_to_sma_5d": close / close.rolling(5).mean() - 1,
            "price_to_sma_20d": close / close.rolling(20).mean() - 1,
        },
        index=prices.index,
    ).loc[:, FEATURE_COLUMNS]

    next_close = close.shift(-1)
    labels = (next_close > close).astype(float)
    labels.loc[next_close.isna()] = float("nan")
    usable = features.notna().all(axis=1)
    return features.loc[usable], labels.loc[usable]


def _new_model() -> object:
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000, random_state=42),
    )


def analyze_prices(prices: pd.DataFrame) -> Analysis:
    features, labels = _features_and_labels(prices)
    labeled = labels.notna()
    labeled_count = int(labeled.sum())
    split = int(labeled_count * 0.8)
    if split < 40 or labeled_count - split < 10:
        raise ValueError(
            "Historique insuffisant : choisissez une période d’au moins un an "
            "pour entraîner et évaluer le modèle."
        )

    train_features = features.loc[labeled].iloc[:split]
    train_labels = labels.loc[labeled].iloc[:split].astype(int)
    if train_labels.nunique() < 2:
        raise ValueError(
            "L’historique d’entraînement ne contient pas assez de variations "
            "de cours pour entraîner le modèle."
        )

    test_features = features.loc[labeled].iloc[split:]
    test_labels = labels.loc[labeled].iloc[split:].astype(int)
    evaluation_model = _new_model()
    evaluation_model.fit(train_features, train_labels)
    test_predictions = evaluation_model.predict(test_features)
    baseline_prediction = int(train_labels.mean() >= 0.5)

    final_model = _new_model()
    final_model.fit(features.loc[labeled], labels.loc[labeled].astype(int))
    latest_features = features.iloc[[-1]]
    classes = list(final_model.classes_)
    probability_up = float(
        final_model.predict_proba(latest_features)[0][classes.index(1)]
    )

    return Analysis(
        prices=prices,
        probability_up=probability_up,
        test_accuracy=float(accuracy_score(test_labels, test_predictions)),
        baseline_accuracy=float(
            accuracy_score(test_labels, [baseline_prediction] * len(test_labels))
        ),
        test_samples=len(test_labels),
    )
