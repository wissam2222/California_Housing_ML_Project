"""Fonctions communes aux 10 notebooks (chargement, split, preprocessing, métriques)."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, f1_score, mean_absolute_error,
                             mean_squared_error, precision_score, r2_score, recall_score)
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "california_housing.csv"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
MODELS.mkdir(exist_ok=True)
RESULTS.mkdir(exist_ok=True)

RANDOM_STATE = 42
TARGET = "median_house_value"
CV = KFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)


def load_data():
    return pd.read_csv(DATA_PATH).drop_duplicates().reset_index(drop=True)


def split_data():
    """Même découpage 80/20 dans tous les notebooks."""
    df = load_data()
    return train_test_split(df.drop(columns=TARGET), df[TARGET],
                            test_size=0.2, random_state=RANDOM_STATE)


def add_features(X):
    """Variables dérivées (la cible n'est jamais utilisée)."""
    X = X.copy()
    X["rooms_per_household"] = X["total_rooms"] / X["households"].replace(0, np.nan)
    X["bedrooms_per_room"] = X["total_bedrooms"] / X["total_rooms"].replace(0, np.nan)
    X["population_per_household"] = X["population"] / X["households"].replace(0, np.nan)
    return X


def make_preprocessor():
    num = Pipeline([("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler())])
    cat = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    return ColumnTransformer([
        ("num", num, make_column_selector(dtype_include=np.number)),
        ("cat", cat, make_column_selector(dtype_exclude=np.number)),
    ])


def make_pipeline(model):
    """Données brutes -> variables dérivées -> preprocessing -> modèle."""
    return Pipeline([("features", FunctionTransformer(add_features)),
                     ("preprocessor", make_preprocessor()),
                     ("model", model)])


def scale_target(model):
    """Standardise le prix pendant l'apprentissage (indispensable pour SVR)."""
    return TransformedTargetRegressor(regressor=model, transformer=StandardScaler())


def price_classes(y_train, y_test):
    """Low / Medium / High, seuils calculés sur le train uniquement."""
    q1, q2 = y_train.quantile([1 / 3, 2 / 3])
    cut = lambda y: pd.cut(y, [-np.inf, q1, q2, np.inf],
                           labels=["Low", "Medium", "High"]).astype(str)
    return cut(y_train), cut(y_test)


def evaluate_regression(models, X_train, X_test, y_train, y_test):
    """Classement par RMSE de validation croisée ; le test sert seulement à confirmer."""
    rows, fitted = [], {}
    for name, model in models.items():
        pipe = make_pipeline(model)
        cv_rmse = -cross_val_score(pipe, X_train, y_train, cv=CV,
                                   scoring="neg_root_mean_squared_error").mean()
        pred = pipe.fit(X_train, y_train).predict(X_test)
        rows.append({"Model": name, "CV_RMSE": cv_rmse,
                     "Test_MAE": mean_absolute_error(y_test, pred),
                     "Test_RMSE": np.sqrt(mean_squared_error(y_test, pred)),
                     "Test_R2": r2_score(y_test, pred)})
        fitted[name] = pipe
        print("OK :", name)
    return pd.DataFrame(rows).sort_values("CV_RMSE").reset_index(drop=True), fitted


def classification_scores(name, y_true, pred):
    return {"Model": name,
            "Accuracy": accuracy_score(y_true, pred),
            "Precision_macro": precision_score(y_true, pred, average="macro", zero_division=0),
            "Recall_macro": recall_score(y_true, pred, average="macro", zero_division=0),
            "F1_macro": f1_score(y_true, pred, average="macro", zero_division=0)}
