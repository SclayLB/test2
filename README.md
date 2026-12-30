# Analyseur boursier avec machine learning

Dashboard Streamlit en français qui récupère les cours ajustés via Yahoo
Finance, calcule des indicateurs de rendement et de volatilité, puis entraîne
une régression logistique pour estimer si le prochain cours de clôture sera en
hausse ou en baisse.

L’évaluation est chronologique : le modèle est mesuré sur les séances les plus
récentes qu’il n’a pas vues à l’entraînement. La référence affichée prédit
toujours la classe la plus fréquente dans les données d’entraînement.

## Lancer le dashboard

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app.py
```

Entrez un symbole boursier tel que `AAPL`, `MSFT` ou `NVDA`, puis choisissez
une période d’historique.

## Déploiement automatique sur Render

Le dépôt peut rester privé. Après avoir poussé les changements sur GitHub :

1. Connectez-vous à [Render](https://dashboard.render.com/) avec GitHub et
   autorisez l’accès au dépôt `SclayLB/test`.
2. Créez un Blueprint depuis le dépôt et sélectionnez le fichier `render.yaml`.
3. Une fois le service créé, Render fournit son URL publique `*.onrender.com`.

Le Blueprint redéploie automatiquement chaque nouveau commit sur la branche
connectée. L’offre gratuite peut mettre le service en veille après une période
d’inactivité ; le premier accès suivant peut donc prendre un peu plus de temps.

## Tests

```bash
python -m unittest discover -s tests
```

Les données sont récupérées auprès de Yahoo Finance et nécessitent une
connexion Internet. Il s’agit d’un prototype éducatif, pas d’un conseil
financier : les estimations de marché peuvent être erronées et les résultats
historiques ne garantissent pas les résultats futurs.