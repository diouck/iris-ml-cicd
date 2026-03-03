"""
Étape 1 — Charger le dataset IRIS et le sauvegarder en local.
Source : sklearn.datasets (pas de dépendance externe/réseau)
"""
import os
import yaml
import pandas as pd
from sklearn.datasets import load_iris


def load_params(path: str = "config/params.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def main():
    params = load_params()
    raw_path = params["data"]["raw_path"]

    # Charger Iris depuis sklearn
    iris = load_iris(as_frame=True)
    df = iris.frame
    # Renommer les colonnes pour lisibilité
    df.columns = [
        "sepal_length",
        "sepal_width",
        "petal_length",
        "petal_width",
        "species",
    ]
    # Mapper les labels numériques vers les noms
    species_map = {0: "setosa", 1: "versicolor", 2: "virginica"}
    df["species"] = df["species"].map(species_map)

    # Sauvegarder
    os.makedirs(os.path.dirname(raw_path), exist_ok=True)
    df.to_csv(raw_path, index=False)
    print(f"[load_data] OK — Donnees IRIS sauvegardees : {raw_path} ({len(df)} lignes)")


if __name__ == "__main__":
    main()