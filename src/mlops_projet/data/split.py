import os
import pandas as pd
from sklearn.model_selection import train_test_split

from mlops_projet.data.load import load_bank_data
from mlops_projet.features.build import build_features, build_target

SEED = 42
TEST_SIZE = 0.2
VAL_SIZE = 0.25


def charger_et_decouper() -> tuple[
    pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series
]:
    df = load_bank_data()
    X = build_features(df)
    y = build_target(df)

    # 1er découpage : tout le fichier -> 80% (temp) + 20% (test)
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=SEED, stratify=y
    )
    # 2e découpage : temp (80%) -> train (60% du fichier) + validation (20 %)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=VAL_SIZE, random_state=SEED, stratify=y_temp
    )

    return X_train, X_val, X_test, y_train, y_val, y_test
