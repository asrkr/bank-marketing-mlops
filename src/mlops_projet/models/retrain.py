"""Réentraîne : le nouveau modèle ne devient @champion que s'il est meilleur."""

import mlflow
import pandas as pd
from mlflow import MlflowClient
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from mlops_projet.data.lots import HISTORIQUE, LOTS
from mlops_projet.data.split import SEED
from mlops_projet.features.build import build_features, build_target
from mlops_projet.models.evaluate import cout_metier
from mlops_projet.models.pipeline import build_pipeline
from mlops_projet.models.train import MODEL_NAME, TRUSTED_TYPES

SEUIL = 0.1  # 5 € / 50 € : le seuil métier du TP 3


def entrainer(df: pd.DataFrame) -> Pipeline:
    return build_pipeline("hgb").fit(build_features(df), build_target(df))


def main() -> None:
    historique = pd.read_parquet(HISTORIQUE)
    lots = sorted(LOTS.glob("lot_*.parquet"))
    recus = [pd.read_parquet(p) for p in lots]

    # Le dernier lot : une moitié pour apprendre, l'autre pour juger
    appris, juge = train_test_split(
        recus[-1],
        test_size=0.5,
        random_state=SEED,
        stratify=recus[-1]["y"],
    )

    ancien = entrainer(historique)
    nouveau = entrainer(pd.concat([historique, *recus[:-1], appris]))

    # Comparaison sur les mêmes clients
    X, y = build_features(juge), build_target(juge)
    cout_ancien = cout_metier(y, ancien.predict_proba(X)[:, 1], SEUIL)
    cout_nouveau = cout_metier(y, nouveau.predict_proba(X)[:, 1], SEUIL)

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("bank-marketing")

    with mlflow.start_run(run_name=f"retrain-{lots[-1].stem}"):
        mlflow.log_params({"model": "hgb", "lot": lots[-1].name, "seuil": SEUIL})
        mlflow.log_metrics({"cout_ancien": cout_ancien, "cout_nouveau": cout_nouveau})
        info = mlflow.sklearn.log_model(
            nouveau,
            name="model",
            skops_trusted_types=TRUSTED_TYPES,
            registered_model_name=MODEL_NAME,
        )

    alias = "champion" if cout_nouveau < cout_ancien else "challenger"
    version = info.registered_model_version
    MlflowClient().set_registered_model_alias(MODEL_NAME, alias, version)

    print(f"ancien : {cout_ancien:.0f} €, nouveau : {cout_nouveau:.0f} € → {alias}")


if __name__ == "__main__":
    main()
