import json

import pytest
import skops.io as sio
from fastapi.testclient import TestClient  # appelle l'API sans lancer de serveur (via httpx)

from mlops_projet.models.pipeline import build_pipeline
from mlops_projet.serving import api

CLIENT = {  # le premier client de bank-full.csv, sans duration ni y
    "age": 58,
    "job": "management",
    "marital": "married",
    "education": "tertiary",
    "default": "no",
    "balance": 2143,
    "housing": "yes",
    "loan": "no",
    "contact": "unknown",
    "day": 5,
    "month": "may",
    "campaign": 1,
    "pdays": -1,
    "previous": 0,
    "poutcome": "unknown",
}


@pytest.fixture(scope="module")
# préparé UNE fois pour tous les tests du fichier
def client(jeu, tmp_path_factory):  # jeu : l'échantillon de tests/conftest.py
    """Un petit modèle appris sur l'échantillon : pas besoin du registre ni de data/."""
    dossier = tmp_path_factory.mktemp("modele")
    # un dossier temporaire, effacé après
    X, y = jeu
    # un petit modèle, enregistré au MÊME format que le vrai (model.skops)
    sio.dump(build_pipeline("hgb").fit(X, y), dossier / "model.skops")
    (dossier / "info.json").write_text(json.dumps({"version": "test", "seuil": 0.1}))
    api.DOSSIER = dossier
    # l'API chargera ce modèle-là, pas modele/
    with TestClient(api.app) as c:  # « with » : lance le démarrage (lifespan)
        yield c  # chaque test reçoit c ; après le dernier, on sort du with


def test_health(client):
    reponse = client.get("/health")
    assert reponse.status_code == 200  # 200 = tout va bien
    assert reponse.json() == {"statut": "ok", "version_modele": "test"}


def test_predict(client):
    reponse = client.post("/predict", json=CLIENT)  # json= : le client dans le corps
    assert reponse.status_code == 200
    resultat = reponse.json()
    assert 0 <= resultat["probabilite"] <= 1
    # la décision doit suivre la règle : appliquer si probabilité >= seuil
    assert resultat["appeler"] == (resultat["probabilite"] >= resultat["seuil"])


def test_metier_inconnu_refuse(client):
    # {**CLIENT, "job": …} : une copie de CLIENT où seul "job" change
    reponse = client.post("/predict", json={**CLIENT, "job": "pilote"})
    assert reponse.status_code == 422  # refusé AVANT d'atteindre le modèle


def test_champ_manquant_refuse(client):
    incomplet = {k: v for k, v in CLIENT.items() if k != "age"}
    assert client.post("/predict", json=incomplet).status_code == 422


def test_regle_entre_colonnes(client):
    incoherent = {**CLIENT, "previous": 3}  # pdays = -1 mais déjà contacté 3 fois
    assert client.post("/predict", json=incoherent).status_code == 422


def test_champ_en_trop_refuse(client):
    # duration n'est pas dans Client : extra="forbid" le refuse
    assert client.post("/predict", json={**CLIENT, "duration": 261}).status_code == 422
