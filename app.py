import streamlit as st
from yfinance.exceptions import YFException

from stock_analyzer import analyze_prices, download_prices


st.set_page_config(page_title="Bourse & ML", page_icon="📈", layout="wide")
st.title("Analyseur boursier avec machine learning")
st.write(
    "Explorez des données historiques et obtenez une estimation expérimentale "
    "de la direction du prochain cours de clôture."
)

with st.sidebar:
    st.header("Paramètres")
    ticker = st.text_input("Symbole boursier", value="AAPL", max_chars=15).strip().upper()
    period = st.selectbox("Historique", options=("1y", "2y", "5y"), index=1)
    analyze = st.button("Analyser", type="primary", use_container_width=True)
    st.caption("Données de marché fournies par Yahoo Finance.")

st.info(
    "Cette démonstration n’est pas un conseil financier. Les marchés sont "
    "imprévisibles ; une probabilité estimée n’est ni une garantie ni une "
    "recommandation d’achat ou de vente."
)

if analyze:
    if not ticker:
        st.error("Saisissez un symbole boursier.")
    else:
        try:
            with st.spinner(f"Récupération et analyse de {ticker}…"):
                prices = download_prices(ticker, period)
                result = analyze_prices(prices)
        except ValueError as error:
            st.error(str(error))
        except YFException as error:
            st.error(
                f"Yahoo Finance n’a pas pu fournir les données : {error}"
            )
        else:
            direction = (
                "Hausse estimée"
                if result.probability_up >= 0.5
                else "Baisse estimée"
            )
            metrics = st.columns(3)
            metrics[0].metric(direction, f"{result.probability_up:.1%}")
            metrics[1].metric(
                "Précision historique (test)",
                f"{result.test_accuracy:.1%}",
                help=f"Mesurée sur {result.test_samples} séances gardées hors entraînement.",
            )
            metrics[2].metric("Référence simple", f"{result.baseline_accuracy:.1%}")

            st.subheader(f"Cours de clôture de {ticker}")
            st.line_chart(result.prices[["Close"]])
            st.caption(
                "Le modèle est une régression logistique entraînée sur les "
                "rendements et volatilités passés. L’évaluation utilise une "
                "séparation chronologique ; les performances passées ne "
                "préjugent pas des résultats futurs."
            )
else:
    st.caption("Choisissez un symbole puis cliquez sur « Analyser ».")
