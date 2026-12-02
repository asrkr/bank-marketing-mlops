from pathlib import Path

import pytest

from mlops_projet.data.load import load_bank_data
from mlops_projet.features.build import build_features, build_target

# 2 000 clients tirés de bank-full.csv : les tests ne dépendent pas du vrai fichier
SAMPLE = Path(__file__).parent / "data" / "bank_sample.csv"


@pytest.fixture(scope="session")
def df():
    return load_bank_data(SAMPLE)


@pytest.fixture(scope="session")
def jeu():
    df = load_bank_data(SAMPLE)
    return build_features(df), build_target(df)
