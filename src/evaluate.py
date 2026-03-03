"""
Étape 4 — Évaluer le modèle et générer les métriques.
- Accuracy, precision, recall, F1-score
- Matrice de confusion (image)
- Classification report (JSON)
- Vérification du seuil minimum d'accuracy
"""
import os
import json
import yaml
import pandas as pd
import numpy as np
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)


def load_params(path: str = "config/params.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def main():
    params = load_params()
    processed_dir = params["data"]["processed_dir"]
    target_col = params["data"]["target_column"]
    numerical_cols = params["features"]["numerical"]
    model_path = params["model"]["output_path"]
    metrics_path = params["evaluate"]["metrics_path"]
    cm_path = params["evaluate"]["confusion_matrix_path"]
    cr_path = params["evaluate"]["classification_report_path"]
    min_accuracy = params["evaluate"]["min_accuracy"]

    # Charger le modèle et les données test
    artifacts = joblib.load(model_path)
    model = artifacts["model"]
    le = artifacts["label_encoder"]

    test_df = pd.read_csv(os.path.join(processed_dir, "test.csv"))
    X_test = test_df[numerical_cols]
    y_test = test_df[target_col]
    y_test_encoded = le.transform(y_test)

    # Prédictions
    y_pred = model.predict(X_test)
    y_pred_labels = le.inverse_transform(y_pred)

    # Métriques
    accuracy = accuracy_score(y_test_encoded, y_pred)
    precision = precision_score(y_test_encoded, y_pred, average="weighted")
    recall = recall_score(y_test_encoded, y_pred, average="weighted")
    f1 = f1_score(y_test_encoded, y_pred, average="weighted")

    metrics = {
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "n_test_samples": len(y_test),
        "model_type": params["model"]["type"],
    }

    # Sauvegarder les métriques
    os.makedirs(os.path.dirname(metrics_path), exist_ok=True)
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    # Classification report détaillé
    report = classification_report(
        y_test, y_pred_labels, output_dict=True
    )
    with open(cr_path, "w") as f:
        json.dump(report, f, indent=2)

    # Matrice de confusion
    cm = confusion_matrix(y_test_encoded, y_pred)
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=le.classes_,
        yticklabels=le.classes_,
        ax=ax,
    )
    ax.set_xlabel("Predit")
    ax.set_ylabel("Reel")
    ax.set_title("Matrice de Confusion - IRIS")
    plt.tight_layout()
    plt.savefig(cm_path, dpi=150)
    plt.close()

    # Affichage
    print("[evaluate] Metriques :")
    for k, v in metrics.items():
        print(f"  {k}: {v}")

    # Vérification du seuil
    if accuracy < min_accuracy:
        print(f"[evaluate] ECHEC : accuracy ({accuracy:.4f}) < seuil ({min_accuracy})")
        exit(1)
    else:
        print(f"[evaluate] OK — Accuracy ({accuracy:.4f}) >= seuil ({min_accuracy})")

    print(f"[evaluate] OK — Rapports sauvegardes dans reports/")


if __name__ == "__main__":
    main()