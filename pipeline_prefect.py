"""
pipeline_prefect.py
Tasks et flows Prefect du projet.
"""

import argparse
import subprocess
import sys
from pathlib import Path

from prefect import flow, task

from model_pipeline import (
    evaluate_model,
    load_model,
    prepare_data,
    save_model,
    train_model,
)

CHEMIN_DATA = "Churn_Modelling.csv"
CHEMIN_MODELE = "models/model.joblib"
FICHIERS_CODE = ["model_pipeline.py", "main.py", "pipeline_prefect.py"]
REPO_URL = "https://github.com/medazizb6/mlops"


# ---------- Tasks : dépendances et code ----------

@task(name="recuperer_projet")
def recuperer_projet():
    """Met à jour le projet depuis le dépôt git distant."""
    if Path(".git").exists():
        subprocess.run(["git", "pull"], check=True)
    else:
        print(f"Pas de dépôt local. Dépôt prévu : {REPO_URL}")


@task(name="installer_dependances")
def installer_dependances():
    """Installe les bibliothèques listées dans requirements.txt."""
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-r", "requirements.txt"],
        check=True,
    )


@task(name="formatage_code")
def formatage_code():
    """Met en forme les fichiers du projet avec black."""
    subprocess.run([sys.executable, "-m", "black", *FICHIERS_CODE], check=True)


@task(name="qualite_code")
def qualite_code():
    """Vérifie la qualité du code avec flake8."""
    subprocess.run(
        [sys.executable, "-m", "flake8", "--max-line-length=120", *FICHIERS_CODE],
        check=True,
    )


@task(name="tests_unitaires")
def tests_unitaires():
    """Exécute les tests unitaires avec pytest."""
    subprocess.run([sys.executable, "-m", "pytest", "test_model_pipeline.py"], check=True)


# ---------- Tasks : données et modèle ----------

@task(name="preparer_donnees")
def preparer_donnees():
    """Charge et sépare les données (appelle prepare_data)."""
    return prepare_data(CHEMIN_DATA)


@task(name="entrainer_modele")
def entrainer_modele(donnees):
    """Entraîne le modèle sur les données d'entraînement."""
    X_train, X_test, y_train, y_test = donnees
    return train_model(X_train, y_train)


@task(name="sauvegarder_modele")
def sauvegarder_modele(modele):
    """Sauvegarde le modèle entraîné."""
    save_model(modele, CHEMIN_MODELE)


@task(name="charger_modele")
def charger_modele():
    """Charge le modèle sauvegardé."""
    return load_model(CHEMIN_MODELE)


@task(name="evaluer_modele")
def evaluer_modele(modele, donnees):
    """Évalue le modèle sur les données de test."""
    X_train, X_test, y_train, y_test = donnees
    return evaluate_model(modele, X_test, y_test)


@task(name="predire")
def predire(modele, donnees):
    """Fait des prédictions sur les données de test."""
    X_train, X_test, y_train, y_test = donnees
    predictions = modele.predict(X_test)
    print("Prédictions :", predictions)
    return predictions


# ---------- Task : API ----------

@task(name="lancer_api")
def lancer_api():
    """Lance l'API FastAPI (app.py) avec uvicorn."""
    subprocess.run(
        [sys.executable, "-m", "uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"],
        check=True,
    )


# ---------- Flows ----------

@flow(name="code")
def flow_code():
    """Suivi du code : format, qualité, tests."""
    formatage_code()
    qualite_code()
    tests_unitaires()


@flow(name="all")
def flow_all():
    """Pipeline complet."""
    recuperer_projet()
    installer_dependances()
    formatage_code()
    qualite_code()
    tests_unitaires()
    donnees = preparer_donnees()
    modele = entrainer_modele(donnees)
    sauvegarder_modele(modele)
    evaluer_modele(modele, donnees)


@flow(name="train")
def flow_entrainement():
    """Préparation des données et entraînement."""
    donnees = preparer_donnees()
    modele = entrainer_modele(donnees)
    sauvegarder_modele(modele)


@flow(name="evaluate")
def flow_evaluate():
    """Chargement du modèle, évaluation et prédiction."""
    modele = charger_modele()
    donnees = preparer_donnees()
    evaluer_modele(modele, donnees)
    predire(modele, donnees)


@flow(name="api")
def flow_api():
    """Lancement de l'API FastAPI."""
    lancer_api()


FLOWS = {
    "all": flow_all,
    "code": flow_code,
    "entrainement": flow_entrainement,
    "evaluate": flow_evaluate,
    "api": flow_api,
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Lancer un flow Prefect")
    parser.add_argument("--flow", required=True, choices=FLOWS.keys())
    args = parser.parse_args()
    FLOWS[args.flow]()