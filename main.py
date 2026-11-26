"""
main.py
Point d'entrée en ligne de commande pour exécuter les étapes du pipeline.
"""

import argparse
import sys

from model_pipeline import (
    evaluate_model,
    load_model,
    prepare_data,
    save_model,
    train_model,
)


def etape_entrainement(args):
    """Prépare les données, entraîne le modèle et le sauvegarde."""
    X_train, X_test, y_train, y_test = prepare_data(
        args.data, test_size=args.test_size, random_state=args.seed
    )
    print(f"Données : {len(X_train)} lignes d'entraînement, {len(X_test)} lignes de test")

    model = train_model(X_train, y_train, n_estimators=args.n_estimators, random_state=args.seed)
    save_model(model, args.model)
    return X_test, y_test


def etape_evaluation(args, X_test=None, y_test=None):
    """Charge le modèle sauvegardé et l'évalue sur les données de test."""
    if X_test is None or y_test is None:
        _, X_test, _, y_test = prepare_data(
            args.data, test_size=args.test_size, random_state=args.seed
        )

    model = load_model(args.model)
    evaluate_model(model, X_test, y_test)


def construire_parser():
    """Définit les sous-commandes et leurs arguments."""
    parser = argparse.ArgumentParser(description="Pipeline Machine Learning")
    sous_commandes = parser.add_subparsers(dest="commande", required=True)

    def ajouter_arguments_communs(p):
        p.add_argument("--data", required=True, help="Chemin du fichier CSV")
        p.add_argument("--model", required=True, help="Chemin du modèle (.joblib)")
        p.add_argument("--test-size", type=float, default=0.2, help="Proportion de test (défaut : 0.2)")
        p.add_argument("--seed", type=int, default=42, help="Graine aléatoire (défaut : 42)")

    p_train = sous_commandes.add_parser("train", help="Entraîner et sauvegarder le modèle")
    ajouter_arguments_communs(p_train)
    p_train.add_argument("--n-estimators", type=int, default=200, help="Nombre d'arbres (défaut : 200)")

    p_eval = sous_commandes.add_parser("evaluate", help="Évaluer un modèle sauvegardé")
    ajouter_arguments_communs(p_eval)

    p_all = sous_commandes.add_parser("all", help="Entraîner puis évaluer")
    ajouter_arguments_communs(p_all)
    p_all.add_argument("--n-estimators", type=int, default=200, help="Nombre d'arbres (défaut : 200)")

    return parser


def main():
    """Lit les arguments et lance l'étape demandée."""
    args = construire_parser().parse_args()

    try:
        if args.commande == "train":
            etape_entrainement(args)
        elif args.commande == "evaluate":
            etape_evaluation(args)
        elif args.commande == "all":
            X_test, y_test = etape_entrainement(args)
            etape_evaluation(args, X_test, y_test)
    except FileNotFoundError as erreur:
        print(f"Erreur : {erreur}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()