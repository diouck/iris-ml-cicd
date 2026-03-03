"""
Tests de qualité des données — exécutés dans le CI/CD.
Vérifie l'intégrité des données brutes et traitées.
"""
import os
import pytest
import pandas as pd
import yaml
import json


@pytest.fixture
def params():
    with open("config/params.yaml", "r") as f:
        return yaml.safe_load(f)


# ---- Tests données brutes ----

class TestRawData:
    def test_raw_file_exists(self, params):
        assert os.path.exists(params["data"]["raw_path"]), "Fichier brut manquant"

    def test_raw_data_shape(self, params):
        df = pd.read_csv(params["data"]["raw_path"])
        assert df.shape[0] == 150, f"Attendu 150 lignes, trouvé {df.shape[0]}"
        assert df.shape[1] == 5, f"Attendu 5 colonnes, trouvé {df.shape[1]}"

    def test_raw_no_missing_values(self, params):
        df = pd.read_csv(params["data"]["raw_path"])
        assert df.isnull().sum().sum() == 0, "Valeurs manquantes détectées"

    def test_raw_columns_present(self, params):
        df = pd.read_csv(params["data"]["raw_path"])
        expected = params["features"]["numerical"] + [params["data"]["target_column"]]
        for col in expected:
            assert col in df.columns, f"Colonne {col} manquante"

    def test_raw_species_values(self, params):
        df = pd.read_csv(params["data"]["raw_path"])
        expected_species = {"setosa", "versicolor", "virginica"}
        actual_species = set(df[params["data"]["target_column"]].unique())
        assert actual_species == expected_species, f"Espèces inattendues: {actual_species}"

    def test_raw_positive_values(self, params):
        df = pd.read_csv(params["data"]["raw_path"])
        for col in params["features"]["numerical"]:
            assert (df[col] >= 0).all(), f"Valeurs négatives dans {col}"

    def test_raw_class_balance(self, params):
        """Vérifie que chaque classe a 50 échantillons."""
        df = pd.read_csv(params["data"]["raw_path"])
        counts = df[params["data"]["target_column"]].value_counts()
        for species, count in counts.items():
            assert count == 50, f"{species}: attendu 50, trouvé {count}"


# ---- Tests données traitées ----

class TestProcessedData:
    def test_processed_files_exist(self, params):
        processed_dir = params["data"]["processed_dir"]
        assert os.path.exists(os.path.join(processed_dir, "train.csv"))
        assert os.path.exists(os.path.join(processed_dir, "test.csv"))

    def test_train_test_split_ratio(self, params):
        processed_dir = params["data"]["processed_dir"]
        train = pd.read_csv(os.path.join(processed_dir, "train.csv"))
        test = pd.read_csv(os.path.join(processed_dir, "test.csv"))
        total = len(train) + len(test)
        test_ratio = len(test) / total
        expected = params["data"]["test_size"]
        assert abs(test_ratio - expected) < 0.10, (
            f"Ratio test {test_ratio:.2f} trop eloigne de {expected}"
        )

    def test_no_data_leakage(self, params):
        """Verifie qu'il n'y a pas de lignes communes entre train et test."""
        processed_dir = params["data"]["processed_dir"]
        train = pd.read_csv(os.path.join(processed_dir, "train.csv"))
        test = pd.read_csv(os.path.join(processed_dir, "test.csv"))
        numerical_cols = params["features"]["numerical"]
        # Compare uniquement sur les colonnes numeriques (les floats)
        # Arrondir pour eviter les problemes de precision
        train_rounded = train[numerical_cols].round(8)
        test_rounded = test[numerical_cols].round(8)
        merged = pd.merge(train_rounded, test_rounded, how="inner")
        assert len(merged) == 0, f"Data leakage : {len(merged)} lignes communes"

    def test_scaler_params_exist(self, params):
        path = os.path.join(params["data"]["processed_dir"], "scaler_params.json")
        assert os.path.exists(path), "scaler_params.json manquant"
        with open(path) as f:
            sp = json.load(f)
        assert "mean" in sp and "scale" in sp