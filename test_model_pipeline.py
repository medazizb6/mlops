"""Tests unitaires des fonctions de model_pipeline.py."""

from model_pipeline import COLONNE_CIBLE, prepare_data, train_model


def test_prepare_data_retire_la_cible_des_variables():
    """La cible ne doit pas se retrouver dans les variables explicatives."""
    X_train, X_test, y_train, y_test = prepare_data("Churn_Modelling.csv")
    assert COLONNE_CIBLE not in X_train.columns
    assert len(X_train) > 0


def test_train_model_predit_le_bon_nombre_de_lignes():
    """Le modèle doit prédire une valeur par ligne de test."""
    X_train, X_test, y_train, y_test = prepare_data("Churn_Modelling.csv")
    modele = train_model(X_train, y_train, n_estimators=10)
    assert len(modele.predict(X_test)) == len(X_test)