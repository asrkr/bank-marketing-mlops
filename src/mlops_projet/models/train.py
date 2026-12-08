import argparse
import hashlib  # pour l'empreinte md5 du fichier de données
import subprocess  # pour lancer « git status » depuis Python

import mlflow
import numpy as np
from sklearn.metrics import average_precision_score

from mlops_projet.data.load import DATA_PATH
from mlops_projet.data.split import SEED, charger_et_decouper
from mlops_projet.models.evaluate import cout_metier, meilleur_seuil
from mlops_projet.models.pipeline import MODELES, SCALERS
from mlops_projet.models.tuning import rechercher

MODEL_NAME = "bank-marketing"  # le nom du modèle dans le registre

SEUILS = np.round(np.arange(0.05, 0.55, 0.05), 2)  # 0.05, 0.10, …, 0.50

TRUSTED_TYPES = [  # types que MLflow doit accepter pour enregistrer nos modèles
    "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor",
    "sklearn.model_selection._split.StratifiedKFold",
    "sklearn.tree._tree.Tree",
]


def main() -> None:
    parser = argparse.ArgumentParser()  # lit --model et --scaler dans le terminal
    parser.add_argument("--model", default="logreg", choices=MODELES)
    parser.add_argument("--scaler", default="standard", choices=list(SCALERS))
    parser.add_argument("--register", action="store_true")  # inscrire au registre ?
    args = parser.parse_args()
    X_train, X_val, X_test, y_train, y_val, y_test = charger_et_decouper()
    md5 = hashlib.md5(open(DATA_PATH, "rb").read()).hexdigest()  # empreinte des données
    dirty = (
        subprocess.run(
            ["git", "status", "--porcelain"],  # dépôt modifié ?
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        != ""
    )

    if args.register and dirty:  # un candidat à la prod vient d'un code commité  ← TP4 (3)
        raise SystemExit("Refusé : commitez d'abord avant --register.")

    mlflow.set_tracking_uri("sqlite:///mlflow.db")  # où MLflow range les runs
    mlflow.set_experiment("bank-marketing")  # le dossier des runs du projet
    with mlflow.start_run(run_name=f"{args.model}-{args.scaler}"):  # 1 run
        recherche = rechercher(args.model, args.scaler, X_train, y_train)  # partie 1
        pipeline = recherche.best_estimator_  # le meilleur réglage, sur tout le train
        proba_val = pipeline.predict_proba(X_val)[:, 1]
        seuil, cout_val = meilleur_seuil(y_val, proba_val, SEUILS)  # choisi en val.
        proba_test = pipeline.predict_proba(X_test)[:, 1]
        mlflow.log_params(
            {
                "model": args.model,
                "scaler": args.scaler,
                "seuil": seuil,
                "seed": SEED,
                **recherche.best_params_,
            }
        )  # COMMENT : paramètres
        mlflow.log_metrics(
            {
                "cv_pr_auc": recherche.best_score_,  # CE QU'IL VAUT : métriques
                "pr_auc": average_precision_score(y_test, proba_test),
                "cout_val": cout_val,  # pour CHOISIR le modèle
                "cout_test": cout_metier(y_test, proba_test, seuil),
            }
        )  # ANNONCER
        mlflow.set_tags({"data_md5": md5, "git_dirty": dirty, "candidat": args.register})
        mlflow.sklearn.log_model(
            pipeline,
            name="model",
            skops_trusted_types=TRUSTED_TYPES,
            registered_model_name=MODEL_NAME if args.register else None,
        )
        print(f"{args.model}-{args.scaler} : seuil={seuil}, cout_val={cout_val:.0f} €")


if __name__ == "__main__":
    main()
