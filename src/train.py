"""
Étape 3 — Entraîner un modèle RandomForest sur les données IRIS.
- Charge les paramètres depuis params.yaml
- Entraîne avec les hyperparamètres configurés
- Sauvegarde le modèle en .joblib
"""
import os
import yaml
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder


def load_params(path: str = "config/params.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def main():
    params = load_params()
    processed_dir = params["data"]["processed_dir"]
    target_col = params["data"]["target_column"]
    numerical_cols = params["features"]["numerical"]
    model_params = params["model"]["params"]
    model_path = params["model"]["output_path"]

    # Charger les données d'entraînement
    train_df = pd.read_csv(os.path.join(processed_dir, "train.csv"))
    X_train = train_df[numerical_cols]
    y_train = train_df[target_col]

    # Encoder le target
    le = LabelEncoder()
    y_train_encoded = le.fit_transform(y_train)

    # Créer et entraîner le modèle
    model = RandomForestClassifier(**model_params)
    model.fit(X_train, y_train_encoded)

    # Sauvegarder le modèle + le label encoder
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    artifacts = {
        "model": model,
        "label_encoder": le,
        "feature_names": numerical_cols,
    }
    joblib.dump(artifacts, model_path)

    # Afficher les importances des features
    importances = dict(zip(numerical_cols, model.feature_importances_))
    print("[train] Feature importances :")
    for feat, imp in sorted(importances.items(), key=lambda x: -x[1]):
        print(f"  {feat}: {imp:.4f}")

    print(f"[train] OK — Modele sauvegarde : {model_path}")


if __name__ == "__main__":
    main()