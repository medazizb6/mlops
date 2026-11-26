"""
model_pipeline.py
Fonctions modularisées du pipeline Machine Learning.
"""

import os

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Colonnes inutiles pour la prédiction
COLONNES_A_SUPPRIMER = ["RowNumber", "CustomerId", "Surname"]
# Colonne à prédire
COLONNE_CIBLE = "Exited"
# Colonnes texte à transformer en nombres
COLONNES_CATEGORIELLES = ["Geography", "Gender"]


def prepare_data(chemin_csv, cible=COLONNE_CIBLE, test_size=0.2, random_state=42):
    """
    Charge le fichier CSV, nettoie les données et les sépare en train/test.

    Retourne : X_train, X_test, y_train, y_test
    """
    if not os.path.exists(chemin_csv):
        raise FileNotFoundError(f"Fichier introuvable : {chemin_csv}")

    df = pd.read_csv(chemin_csv)
    df = df.drop(columns=[c for c in COLONNES_A_SUPPRIMER if c in df.columns])
    df = df.dropna(subset=[cible]).drop_duplicates()

    X = df.drop(columns=[cible])
    y = df[cible]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    return X_train, X_test, y_train, y_test


def _construire_preprocesseur(X):
    """
    Prépare les transformations : standardisation des colonnes numériques
    et encodage one-hot des colonnes texte.
    """
    colonnes_cat = [c for c in COLONNES_CATEGORIELLES if c in X.columns]
    colonnes_num = [c for c in X.columns if c not in colonnes_cat]

    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), colonnes_num),
            ("cat", OneHotEncoder(handle_unknown="ignore"), colonnes_cat),
        ]
    )


def train_model(X_train, y_train, n_estimators=200, max_depth=None, random_state=42):
    """
    Construit le pipeline (prétraitement + RandomForest) et l'entraîne.

    Retourne : le pipeline entraîné
    """
    pipeline = Pipeline(
        steps=[
            ("preprocessing", _construire_preprocesseur(X_train)),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=n_estimators,
                    max_depth=max_depth,
                    random_state=random_state,
                    class_weight="balanced",
                ),
            ),
        ]
    )
    pipeline.fit(X_train, y_train)
    return pipeline


def evaluate_model(model, X_test, y_test, afficher=True):
    """
    Évalue le modèle sur les données de test et affiche les performances.

    Retourne : un dictionnaire contenant les métriques
    """
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metriques = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, y_proba),
    }

    if afficher:
        print("=== Évaluation du modèle ===")
        for nom, valeur in metriques.items():
            print(f"{nom:>10} : {valeur:.4f}")
        print("\nMatrice de confusion :")
        print(confusion_matrix(y_test, y_pred))
        print("\nRapport de classification :")
        print(classification_report(y_test, y_pred, zero_division=0))

    return metriques


def save_model(model, chemin_modele):
    """
    Sauvegarde le modèle entraîné dans un fichier avec joblib.
    Crée le dossier de destination s'il n'existe pas.
    """
    dossier = os.path.dirname(chemin_modele)
    if dossier:
        os.makedirs(dossier, exist_ok=True)
    joblib.dump(model, chemin_modele)
    print(f"Modèle sauvegardé : {chemin_modele}")


def load_model(chemin_modele):
    """
    Charge un modèle sauvegardé avec joblib.

    Retourne : le modèle chargé
    """
    if not os.path.exists(chemin_modele):
        raise FileNotFoundError(f"Modèle introuvable : {chemin_modele}")
    return joblib.load(chemin_modele)