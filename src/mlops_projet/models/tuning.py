import argparse

from sklearn.model_selection import GridSearchCV, StratifiedKFold

from mlops_projet.data.split import charger_et_decouper
from mlops_projet.models.pipeline import build_pipeline

GRILLES = {
    "logreg": {
        "modele__C": [0.01, 0.1, 1.0],
    },
    "hgb": {
        "modele__learning_rate": [0.05, 0.1],
        "modele__max_depth": [3, None],
    },
    "rf": {
        "modele__max_depth": [10, None],
        "modele__min_samples_leaf": [1, 5],
    },
    "knn": {
        "modele__n_neighbors": [25, 50, 100],
    },
}


def rechercher(model: str, scaler: str, X, y) -> GridSearchCV:
    """Optimise les hyperparamètres d'un pipeline via GridSearchCV (PR AUC)."""
    if model not in GRILLES:
        raise ValueError(f"Aucune grille définie pour le modèle : {model}")

    recherche = GridSearchCV(
        estimator=build_pipeline(model, scaler),
        param_grid=GRILLES[model],
        scoring="average_precision",
        cv=StratifiedKFold(3, shuffle=True, random_state=42),
        n_jobs=-1,
    )
    recherche.fit(X, y)
    return recherche


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Recherche d'hyperparamètres par validation croisée (PR AUC)."
    )
    parser.add_argument(
        "--model",
        type=str,
        default="logreg",
        choices=list(GRILLES.keys()),
        help="Modèle à entraîner (logreg, hgb, rf, knn)",
    )
    parser.add_argument(
        "--scaler",
        type=str,
        default="standard",
        choices=["standard", "robust", "minmax"],
        help="Normalisation des variables numériques",
    )
    args = parser.parse_args()

    # 1. Découpage train / test (on garde le test de côté)
    X_train, X_val, X_test, y_train, y_val, y_test = charger_et_decouper()

    # 2. Recherche sur le jeu d'entraînement uniquement
    recherche = rechercher(args.model, args.scaler, X_train, y_train)

    # 3. Affichage de chaque essai
    print(f"\n--- Résultats pour {args.model} (scaler={args.scaler}) ---")
    resultats = recherche.cv_results_
    for params, mean_score, std_score in zip(
        resultats["params"],
        resultats["mean_test_score"],
        resultats["std_test_score"],
        strict=False,
    ):
        print(f"Paramètres : {params} -> PR AUC : {mean_score:.4f} (± {std_score:.4f})")

    # 4. Affichage du meilleur résultat
    print("\n--- Meilleure configuration ---")
    print(f"Meilleurs paramètres : {recherche.best_params_}")
    print(f"Meilleur score PR AUC : {recherche.best_score_:.4f}")


if __name__ == "__main__":
    main()
