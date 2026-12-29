import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import pandas as pd
import skops.io as sio
from fastapi import FastAPI  # crée l'application et ses routes
from pydantic import BaseModel, ConfigDict, Field, model_validator  # décrit et vérifie les données

from mlops_projet.features.build import build_features

# où lire le modèle : modele/ par défaut, changeable sans toucher au code (MODELE_DIR=…)
DOSSIER = Path(os.environ.get("MODELE_DIR", "modele"))

TYPES_DE_CONFIANCE = [  # les seuls types que skops accepte de charger (sécurité, ≠ pickle)
    "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor",
    "sklearn.model_selection._split.StratifiedKFold",
    "sklearn.tree._tree.Tree",
]

OuiNon = Literal["yes", "no"]  # raccourci : n'accepte que "yes" ou "no"


class Client(BaseModel):  # le CONTRAT d'entrée : un JSON qui ne le respecte pas → 422
    """Ce que l'API attend : un client, sans duration (fuite) ni y (la réponse)."""

    model_config = ConfigDict(extra="forbid")  # aucun champ en plus : "duration" → 422

    age: int = Field(ge=18, le=100)  # ge : ≥, le : ≤ ; mêmes bornes que schema.py
    job: Literal[
        "admin.",
        "blue-collar",
        "entrepreneur",
        "housemaid",
        "management",
        "retired",
        "self-employed",
        "services",
        "student",
        "technician",
        "unemployed",
        "unknown",
    ]  # liste fermée : "pilote" → 422
    marital: Literal["divorced", "married", "single"]
    education: Literal["primary", "secondary", "tertiary", "unknown"]
    default: OuiNon
    balance: int
    housing: OuiNon
    loan: OuiNon
    contact: Literal["cellular", "telephone", "unknown"]
    day: int = Field(ge=1, le=31)
    month: Literal[
        "jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"
    ]
    campaign: int = Field(ge=1)
    pdays: int = Field(ge=-1)  # -1 = jamais contacté
    previous: int = Field(ge=0)
    poutcome: Literal["failure", "other", "success", "unknown"]

    @model_validator(mode="after")  # vérifié APRÈS les champs : une règle entre colonnes
    def jamais_contacte_coherent(self):  # la même règle que schema.py
        if (self.pdays == -1) != (self.previous == 0):
            raise ValueError("pdays vaut -1 si et seulement si previous vaut 0")
        return self


class Prediction(BaseModel):  # la forme de la RÉPONSE
    """Ce que l'API renvoie."""

    probabilite: float  # probabilité que le client souscrive
    appeler: bool  # la décision métier : probabilite >= seuil
    seuil: float
    version_modele: str


modele = {}  # la boîte où l'on range le modèle chargé


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Au démarrage : charger le modèle UNE fois (pas à chaque requête)."""
    modele["pipeline"] = sio.load(DOSSIER / "model.skops", trusted=TYPES_DE_CONFIANCE)
    modele["info"] = json.loads((DOSSIER / "info.json").read_text())  # version, seuil
    yield  # ici, le serveur tourne et répond aux requêtes
    modele.clear()  # à l'arrêt


app = FastAPI(title="Bank Marketing : qui appeler ?", lifespan=lifespan)


@app.get("/health")  # GET : on LIT l'état du service
def health() -> dict:
    """Le service répond-il, et quel modèle sert-il ?"""
    return {"statut": "ok", "version_modele": str(modele["info"]["version"])}


@app.post("/predict")  # POST : on ENVOIE un client dans le corps de la requête
def predict(client: Client) -> Prediction:  # FastAPI vérifie le JSON avec Client avant d'entrer
    """Un client → sa probabilité de souscrire et la décision d'appeler."""
    # objet Pydantic → dictionnaire → tableau d'UNE ligne → mêmes colonnes qu'à l'entraînement
    X = build_features(pd.DataFrame([client.model_dump()]))
    proba = float(modele["pipeline"].predict_proba(X)[0, 1])  # ligne 0, classe 1 (« souscrit »)
    seuil = modele["info"]["seuil"]
    return Prediction(
        probabilite=round(proba, 3),
        appeler=proba >= seuil,
        seuil=seuil,
        version_modele=str(modele["info"]["version"]),
    )
