# California Housing - Projet Machine Learning

Projet réalisé en binôme : prédiction du prix médian des logements (régression), classification Low / Medium / High, clustering et suivi avec MLflow.

## Données
`data/california_housing.csv` : 20 640 districts (recensement californien de 1990), 9 variables explicatives, cible `median_house_value`.

## Structure
| Fichier | Contenu | Auteur |
|---|---|---|
| `notebooks/utils.py` | Fonctions communes | Membre 1 |
| `01_Data_Exploration` | Analyse exploratoire | Membre 1 |
| `02_Data_Preprocessing` | Imputation, encodage, scaling, variables dérivées | Membre 1 |
| `03_Clustering_PCA` | PCA, K-Means, hiérarchique, DBSCAN | Membre 1 |
| `04_Classification` | 5 classifieurs, ROC-AUC | Membre 1 |
| `05_Regression` | Modèles linéaires, polynomial, KNN | Membre 2 |
| `06_SVM_Kernels` | SVR et SVC (linear, poly, RBF) | Membre 1 |
| `07_Decision_Trees` | Profondeur, sur-apprentissage, importance | Membre 2 |
| `08_Ensemble_Learning` | Forêts, boosting, bagging, voting, stacking | Membre 2 |
| `09_Model_Optimization` | RandomizedSearchCV, modèle final | Membre 2 |
| `10_MLflow_Experiments` | Suivi des expériences | Membre 2 |

## Résultats principaux (jeu de test, 20 %)
| Tâche | Meilleur modèle | Score |
|---|---|---|
| Régression | Hist Gradient Boosting optimisé | R² = 0,847 ; RMSE ≈ 44 800 $ ; MAE ≈ 29 400 $ |
| Classification (notebook 04) | Random Forest | F1 macro = 0,819 ; ROC-AUC = 0,942 |
| Ensemble (notebook 08) | Stacking (classification) | F1 macro = 0,827 |

## Exécution
```bash
pip install -r requirements.txt
jupyter notebook
```
Ouvrir les notebooks du dossier `notebooks/`. Chacun s'exécute indépendamment (il utilise `utils.py`).

MLflow (depuis la racine, après le notebook 10) :
```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

## Limites
- Données de 1990 : les prix ne reflètent pas le marché actuel.
- Prix plafonné à 500 001 $.
- Découpage aléatoire : des districts voisins peuvent se trouver dans le train et le test, ce qui peut rendre les scores optimistes.
