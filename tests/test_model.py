"""
Tests de qualité du modèle — exécutés dans le CI/CD.
Vérifie les performances et la cohérence du modèle entraîné.
"""
import os
import json
import pytest
import yaml
import joblib
import pandas as pd
import numpy as np


@pytest.fixture
def params():
    with open("config/params.yaml", "r") as f:
        return yaml.safe_load(f)


@pytest.fixture
def model_artifacts(params):
    model_path = params["model"]["output_path"]
    if not os.path.exists(model_path):
        pytest.skip("Modèle non encore entraîné")
    return joblib.load(model_path)


@pytest.fixture
def metrics(params):
    metrics_path = params["evaluate"]["metrics_path"]
    if not os.path.exists(metrics_path):
        pytest.skip("Métriques non encore générées")
    with open(metrics_path) as f:
        return json.load(f)


# ---- Tests modèle ----

class TestModel:
    def test_model_file_exists(self, params):
        assert os.path.exists(params["model"]["output_path"]), "Fichier modèle manquant"

    def test_model_has_required_keys(self, model_artifacts):
        required = {"model", "label_encoder", "feature_names"}
        assert required.issubset(set(model_artifacts.keys())), (
            f"Clés manquantes dans artifacts: {required - set(model_artifacts.keys())}"
        )

    def test_model_can_predict(self, model_artifacts, params):
        """Verifie que le modele peut faire des predictions."""
        model = model_artifacts["model"]
        feature_names = model_artifacts["feature_names"]
        # Creer un exemple avec les noms de colonnes (evite le warning sklearn)
        X_dummy = pd.DataFrame([[5.1, 3.5, 1.4, 0.2]], columns=feature_names)
        pred = model.predict(X_dummy)
        assert len(pred) == 1, "Prediction echouee"
        assert pred[0] in [0, 1, 2], f"Classe inattendue : {pred[0]}"

    def test_model_classes(self, model_artifacts):
        le = model_artifacts["label_encoder"]
        expected = {"setosa", "versicolor", "virginica"}
        actual = set(le.classes_)
        assert actual == expected, f"Classes inattendues: {actual}"

    def test_model_feature_names(self, model_artifacts, params):
        expected = params["features"]["numerical"]
        actual = model_artifacts["feature_names"]
        assert actual == expected, f"Features inattendues: {actual}"


# ---- Tests métriques ----

class TestMetrics:
    def test_metrics_file_exists(self, params):
        path = params["evaluate"]["metrics_path"]
        assert os.path.exists(path), "Fichier métriques manquant"

    def test_accuracy_above_threshold(self, metrics, params):
        min_acc = params["evaluate"]["min_accuracy"]
        assert metrics["accuracy"] >= min_acc, (
            f"Accuracy {metrics['accuracy']} < seuil {min_acc}"
        )

    def test_f1_score_above_threshold(self, metrics):
        assert metrics["f1_score"] >= 0.85, (
            f"F1 score {metrics['f1_score']} < 0.85"
        )

    def test_all_metrics_present(self, metrics):
        required = {"accuracy", "precision", "recall", "f1_score"}
        assert required.issubset(set(metrics.keys())), (
            f"Métriques manquantes: {required - set(metrics.keys())}"
        )

    def test_metrics_in_valid_range(self, metrics):
        for key in ["accuracy", "precision", "recall", "f1_score"]:
            assert 0 <= metrics[key] <= 1, f"{key} hors limites: {metrics[key]}"


# ---- Tests rapports ----

class TestReports:
    def test_confusion_matrix_exists(self, params):
        path = params["evaluate"]["confusion_matrix_path"]
        if not os.path.exists(path):
            pytest.skip("Matrice de confusion non encore générée")
        assert os.path.getsize(path) > 0, "Fichier confusion matrix vide"

    def test_classification_report_exists(self, params):
        path = params["evaluate"]["classification_report_path"]
        if not os.path.exists(path):
            pytest.skip("Classification report non encore généré")
        with open(path) as f:
            report = json.load(f)
        assert "accuracy" in report, "Clé 'accuracy' manquante dans le report"