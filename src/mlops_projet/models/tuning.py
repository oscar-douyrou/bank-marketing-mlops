import argparse

from sklearn.model_selection import GridSearchCV, StratifiedKFold

from mlops_projet.data.split import charger_et_decouper
from mlops_projet.models.pipeline import build_pipeline

GRILLES = {
    "logreg": {"modele__C": [0.01, 0.1, 1.0]},
    "hgb": {
        "modele__learning_rate": [0.05, 0.1],
        "modele__max_depth": [3, None],
    },
    "rf": {
        "modele__max_depth": [10, None],
        "modele__min_samples_leaf": [1, 5],
    },
    "knn": {"modele__n_neighbors": [25, 50, 100]},
}


def rechercher(model, scaler, X, y):
    """Entraîne et compare les réglages par validation croisée."""
    recherche = GridSearchCV(
        estimator=build_pipeline(model, scaler),
        param_grid=GRILLES[model],
        scoring="average_precision",
        cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=42),
        n_jobs=-1,
    )
    return recherche.fit(X, y)


def main():
    parser = argparse.ArgumentParser(description="Compare les réglages d'un modèle.")
    parser.add_argument("--model", required=True, choices=GRILLES)
    parser.add_argument("--scaler", required=True, choices=("standard", "robust", "minmax"))
    args = parser.parse_args()

    X_train, _, _, y_train, _, _ = charger_et_decouper()
    recherche = rechercher(args.model, args.scaler, X_train, y_train)

    resultats = recherche.cv_results_
    for params, score in zip(
        resultats["params"], resultats["mean_test_score"], strict=True
    ):
        print(f"{params} → {score:.3f}")

    print(f"Meilleurs paramètres : {recherche.best_params_}")
    print(f"PR AUC (CV) = {recherche.best_score_:.3f}")


if __name__ == "__main__":
    main()