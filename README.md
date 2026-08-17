# California Housing ML Pipeline

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-machine%20learning-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Pipeline de datamining consacré à la prédiction de la valeur médiane des logements en
Californie. Le projet couvre la qualité des données, l'exploration, la détection d'observations
atypiques, la comparaison de cinq modèles de régression et l'optimisation d'une forêt aléatoire.

Projet réalisé dans le cadre de la SAÉ 5.03 du BUT 3 Science des Données.

![Valeurs immobilières par localisation](reports/figures/housing-value-map.png)

## Résultats principaux

Les résultats ci-dessous sont régénérés par le script sur le jeu de test fixe :

- **20 640 observations** et **9 variables prédictives** ;
- **207 valeurs manquantes**, traitées par imputation médiane dans le pipeline ;
- **5 modèles** comparés avec RMSE, MAE et R² ;
- **2 456 observations (11,9 %)** signalées avec l'IQR mais conservées, car elles peuvent
  représenter des zones californiennes réellement denses ou coûteuses ;
- meilleur modèle de base : **Random Forest**, avec **R² = 0,8165** ;
- Random Forest optimisé : **RMSE = 48 988 $**, **MAE = 31 588 $** et **R² = 0,8169** ;
- meilleurs paramètres de la petite grille : 100 arbres, profondeur libre et au moins deux
  observations par feuille.

Les métriques détaillées sont disponibles dans [`reports/metrics.csv`](reports/metrics.csv).

![Comparaison des modèles](reports/figures/model-comparison.png)

La faible amélioration après réglage est elle-même informative : la grille confirme que le
modèle de base était déjà proche du meilleur compromis testé. Elle ne prouve pas que ces
paramètres sont optimaux pour toutes les stratégies de validation.

## Structure

```text
California-Housing-ML-Pipeline/
├── data/
│   ├── housing.csv              # Snapshot utilisé dans la SAE
│   └── README.md                # Provenance et dictionnaire synthétique
├── docs/
│   └── MODERNIZATION_REPORT.md  # Corrections, raisons et limites
├── reports/
│   ├── figures/                 # Quatre figures reproductibles
│   ├── metrics.csv              # Comparaison des modèles
│   └── summary.json             # Résumé machine-readable
├── src/
│   └── housing_pipeline.py      # Pipeline complet
├── tests/
│   └── test_housing_pipeline.py
└── requirements.txt
```

## Installation

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Exécution

```powershell
python src/housing_pipeline.py --input data/housing.csv --output reports
```

Le script produit automatiquement :

- la distribution de la variable cible ;
- une carte statique des valeurs immobilières ;
- la comparaison des modèles ;
- le graphique des prédictions du Random Forest optimisé ;
- un CSV de métriques et un résumé JSON.

## Méthode

1. Validation du schéma et contrôle de qualité.
2. Signalement des valeurs atypiques avec la règle des 1,5 IQR.
3. Découpage fixe 80 % apprentissage / 20 % test.
4. Imputation, standardisation et encodage dans des pipelines sans fuite de données.
5. Comparaison de Linear Regression, Decision Tree, Random Forest, Gradient Boosting et SVR.
6. Réglage ciblé du Random Forest avec `GridSearchCV`.
7. Évaluation finale sur les observations jamais utilisées pour l'entraînement.

Le [rapport de modernisation](docs/MODERNIZATION_REPORT.md) détaille ce qui a été corrigé,
pourquoi, et les limites à présenter en entretien.

## Vérification locale

```powershell
python -m unittest -v tests/test_housing_pipeline.py
ruff check src tests
python -m compileall -q src tests
```

## Limites

Les données sont issues du recensement américain de 1990 et représentent des groupes de blocs,
pas des maisons individuelles. Le modèle est un exercice académique et ne doit pas être utilisé
pour estimer un bien actuel ou prendre une décision financière.

## Licence

Le code est distribué sous licence [MIT](LICENSE). La provenance du jeu de données est documentée
dans [`data/README.md`](data/README.md).
