import numpy as np
import pytest

from mlops_projet.models.pipeline import (
    CATEGORIELLES,
    MODELES,
    NUMERIQUES,
    SCALERS,
    TAUX_MOIS,
    build_pipeline,
)


def test_toutes_les_colonnes(jeu):
    X, _ = jeu
    assert sorted(NUMERIQUES + CATEGORIELLES + TAUX_MOIS) == sorted(X.columns)


@pytest.mark.parametrize("model", MODELES)
def test_proba_entre_0_et_1(jeu, model):
    X, y = jeu
    proba = build_pipeline(model).fit(X, y).predict_proba(X)[:, 1]
    assert ((proba >= 0) & (proba <= 1)).all()


@pytest.mark.parametrize("scaler", list(SCALERS))
def test_normalisation_choisie(scaler):
    pipe = build_pipeline("logreg", scaler)
    assert isinstance(pipe.named_steps["preparation"].transformers[0][1], SCALERS[scaler])


def test_deterministe(jeu):
    X, y = jeu
    p1, p2 = (build_pipeline("hgb").fit(X, y).predict_proba(X) for _ in range(2))
    assert np.allclose(p1, p2)


def test_categorie_inconnue(jeu):
    X, y = jeu
    nouveau = X.head(1).assign(job="astronaut")
    assert build_pipeline("logreg").fit(X, y).predict_proba(nouveau).shape == (1, 2)


@pytest.mark.parametrize(("model", "scaler"), [("arbre", "standard"), ("logreg", "log")])
def test_noms_inconnus(model, scaler):
    with pytest.raises(ValueError):
        build_pipeline(model, scaler)
