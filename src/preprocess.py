"""
Étape 2 — Prétraitement et split train/test.
- Vérification de la qualité des données
- Normalisation des features numériques
- Split stratifié train/test
"""
import os
import yaml
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_params(path: str = "config/params.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def validate_data(df: pd.DataFrame, params: dict) -> None:
    """Vérifications de qualité sur les données brutes."""
    numerical_cols = params["features"]["numerical"]
    target_col = params["data"]["target_column"]

    # Pas de valeurs manquantes
    assert df.isnull().sum().sum() == 0, "ERREUR: Valeurs manquantes detectees !"

    # Colonnes attendues présentes
    expected_cols = numerical_cols + [target_col]
    for col in expected_cols:
        assert col in df.columns, f"ERREUR: Colonne manquante : {col}"

    # Pas de doublons complets
    n_duplicates = df.duplicated().sum()
    if n_duplicates > 0:
        print(f"[preprocess] ATTENTION: {n_duplicates} doublons trouves (conserves)")

    # Vérification des types numériques
    for col in numerical_cols:
        assert pd.api.types.is_numeric_dtype(df[col]), f"ERREUR: {col} n'est pas numerique"

    # Vérification des valeurs positives
    for col in numerical_cols:
        assert (df[col] >= 0).all(), f"ERREUR: Valeurs negatives dans {col}"

    print("[preprocess] OK — Validation des donnees OK")


def main():
    params = load_params()
    raw_path = params["data"]["raw_path"]
    processed_dir = params["data"]["processed_dir"]
    test_size = params["data"]["test_size"]
    random_state = params["data"]["random_state"]
    target_col = params["data"]["target_column"]
    numerical_cols = params["features"]["numerical"]

    # Charger les données brutes
    df = pd.read_csv(raw_path)
    print(f"[preprocess] Données chargées : {df.shape}")

    # Valider
    validate_data(df, params)

    # Séparer features et target
    X = df[numerical_cols].copy()
    y = df[target_col].copy()

    # Split stratifié
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    # Normaliser les features numériques
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train), columns=numerical_cols, index=X_train.index
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test), columns=numerical_cols, index=X_test.index
    )

    # Recombiner features + target (reset index des deux cotes pour alignement)
    train_df = pd.concat([X_train_scaled.reset_index(drop=True), y_train.reset_index(drop=True)], axis=1)
    test_df = pd.concat([X_test_scaled.reset_index(drop=True), y_test.reset_index(drop=True)], axis=1)

    # Sauvegarder les scaler params pour reproductibilité
    scaler_params = {
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
    }

    # Sauvegarder
    os.makedirs(processed_dir, exist_ok=True)
    train_df.to_csv(os.path.join(processed_dir, "train.csv"), index=False)
    test_df.to_csv(os.path.join(processed_dir, "test.csv"), index=False)

    # Sauvegarder les paramètres du scaler
    import json
    with open(os.path.join(processed_dir, "scaler_params.json"), "w") as f:
        json.dump(scaler_params, f, indent=2)

    print(f"[preprocess] OK — Train : {train_df.shape}, Test : {test_df.shape}")
    print(f"[preprocess] OK — Fichiers sauvegardes dans {processed_dir}/")


if __name__ == "__main__":
    main()