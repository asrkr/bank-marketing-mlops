"""Choisit le champion et le challenger parmi les modèles inscrits au registre."""

import mlflow
from mlflow import MlflowClient

from src.mlops_projet.models.train import MODEL_NAME


def main() -> None:
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    client = MlflowClient()  # l'objet qui parle au registre (cours, slide 4)
    runs = mlflow.search_runs(  # les candidats, du moins cher au plus cher
        experiment_names=["bank-marketing"],
        filter_string="tags.candidat = 'True'",  # seulement ceux inscrits (--register)
        order_by=["metrics.____ ASC", "attributes.start_time ASC"],
    )
    champion = runs.iloc[0]  # le moins cher
    autres = runs[runs["params.model"] != champion["params.model"]]
    challenger = autres.iloc[0]  # le meilleur d'un AUTRE type de modèle
    for alias, run in [("champion", champion), ("challenger", challenger)]:
        version = client.search_model_versions(f"run_id = '{run.run_id}'")[0].version
        client.set_registered_model_alias(MODEL_NAME, alias, version)  # pose l'alias sur la version
        print(
            f"@{alias} : version {version}, {run['params.model']} ({run['metrics.cout_val']:.0f} €)"
        )


if __name__ == "__main__":
    main()
