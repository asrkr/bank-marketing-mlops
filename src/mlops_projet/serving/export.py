import json
import shutil
from pathlib import Path

import mlflow
from mlflow import MlflowClient

from mlops_projet.models.train import MODEL_NAME  # "bank-marketing", le nom dans le registre

DOSSIER = Path("modele")  # ce que l'API chargera (à la racine, ignoré par Git)


def main() -> None:
    mlflow.set_tracking_uri("sqlite:///mlflow.db")  # le registre est dans ce fichier
    client = MlflowClient()  # l'objet qui pose des questions au registre
    version = client.get_model_version_by_alias(MODEL_NAME, "champion")  # qui est en prod ?
    run = client.get_run(version.run_id)  # le run qui l'a produit : paramètres, métriques
    shutil.rmtree(DOSSIER, ignore_errors=True)  # on repart d'un dossier vide
    # copie les fichiers du champion (dont model.skops) de mlruns/ vers modele/
    mlflow.artifacts.download_artifacts(f"models:/{MODEL_NAME}@champion", dst_path=str(DOSSIER))
    info = {  # la fiche que l'API lira : quel modèle, quel seuil
        "nom": MODEL_NAME,
        "version": version.version,
        "modele": run.data.params.get("model", "hgb"),  # .get(clé, valeur si absente)
        "seuil": float(run.data.params.get("seuil", 0.1)),  # le seuil choisi en validation
        "run_id": version.run_id,
    }
    (DOSSIER / "info.json").write_text(json.dumps(info, indent=2))  # dict → texte JSON
    print(
        f"@champion exporté dans {DOSSIER}/ : version {info['version']}, "
        f"{info['modele']}, seuil {info['seuil']}"
    )


if __name__ == "__main__":  # vrai seulement quand on lance le fichier (python -m …)
    main()
