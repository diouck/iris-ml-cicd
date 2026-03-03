"""
Étape 5 — Détection de Data Drift avec Evidently 0.7.x
- Compare les données de référence (train) avec les données courantes (test)
- Génère un rapport HTML interactif
- Génère un rapport JSON pour CI/CD
"""
import os
import json
import yaml
import pandas as pd
import numpy as np

from evidently import Report
from evidently.presets import DataDriftPreset, DataSummaryPreset


def load_params(path: str = "config/params.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def simulate_drift(df: pd.DataFrame, columns: list, noise_level: float = 0.0) -> pd.DataFrame:
    """
    Simule du drift en ajoutant du bruit gaussien.
    noise_level=0 : pas de drift (mode normal)
    noise_level>0 : drift artificiel pour tester le pipeline
    """
    if noise_level <= 0:
        return df

    df_drifted = df.copy()
    for col in columns:
        if col in df_drifted.columns and pd.api.types.is_numeric_dtype(df_drifted[col]):
            std = df_drifted[col].std()
            noise = np.random.normal(0, noise_level * std, size=len(df_drifted))
            df_drifted[col] = df_drifted[col] + noise
    return df_drifted


def main():
    params = load_params()
    numerical_cols = params["features"]["numerical"]
    reference_path = params["drift"]["reference_data_path"]
    current_path = params["drift"]["current_data_path"]
    report_html_path = params["drift"]["report_path"]
    report_json_path = params["drift"]["report_json_path"]

    # Charger les données
    reference_df = pd.read_csv(reference_path)
    current_df = pd.read_csv(current_path)

    # Garder uniquement les features numériques
    ref_features = reference_df[numerical_cols]
    cur_features = current_df[numerical_cols]

    # (Optionnel) Simuler du drift — décommenter pour tester
    # cur_features = simulate_drift(cur_features, numerical_cols, noise_level=2.0)

    # Créer le rapport — API Evidently 0.7.x
    drift_report = Report([
        DataDriftPreset(),
        DataSummaryPreset(),
    ])

    # .run() : (current, reference) en positionnels
    my_eval = drift_report.run(cur_features, ref_features)

    # Sauvegarder HTML
    os.makedirs(os.path.dirname(report_html_path), exist_ok=True)
    my_eval.save_html(report_html_path)

    # Extraire les résultats en dict/JSON
    try:
        report_dict = my_eval.dict()
    except AttributeError:
        try:
            report_dict = json.loads(my_eval.json())
        except Exception:
            report_dict = {}

    with open(report_json_path, "w") as f:
        json.dump(report_dict, f, indent=2, default=str)

    # Analyser le drift
    drift_detected = False
    drift_results = {}

    # Parser les résultats
    raw_str = json.dumps(report_dict, default=str).lower()

    if '"dataset_drift": true' in raw_str:
        drift_detected = True
        drift_results["dataset_drift"] = True
    else:
        drift_results["dataset_drift"] = False

    # Tenter d'extraire les détails par feature
    metrics_list = report_dict.get("metrics", [])
    for metric_result in metrics_list:
        metric_id = metric_result.get("metric", "")
        result = metric_result.get("result", {})

        if "DriftTable" in str(metric_id) or "DatasetDrift" in str(metric_id):
            if "drift_share" in result:
                drift_results["drift_share"] = result["drift_share"]
            if "dataset_drift" in result:
                drift_results["dataset_drift"] = result["dataset_drift"]
                if result["dataset_drift"]:
                    drift_detected = True

            drift_by_columns = result.get("drift_by_columns", {})
            for col_name, col_data in drift_by_columns.items():
                if isinstance(col_data, dict):
                    drift_results[f"{col_name}_drift"] = col_data.get("drift_detected", False)
                    p_val = col_data.get("drift_score", None)
                    if p_val is not None:
                        drift_results[f"{col_name}_p_value"] = round(float(p_val), 4)

    # Sauvegarder le résumé
    drift_summary_path = os.path.join(os.path.dirname(report_html_path), "drift_summary.json")
    with open(drift_summary_path, "w") as f:
        json.dump(drift_results, f, indent=2)

    # Affichage
    print("[drift] Resultats de detection de drift :")
    for k, v in drift_results.items():
        print(f"  {k}: {v}")

    if drift_detected:
        print(f"[drift] ATTENTION: DRIFT DETECTE -- considerer un re-entrainement")
    else:
        print(f"[drift] OK — Pas de drift significatif detecte")

    print(f"[drift] Rapport HTML : {report_html_path}")
    print(f"[drift] Rapport JSON : {report_json_path}")

    return drift_detected


if __name__ == "__main__":
    drift = main()
    exit(1 if drift else 0)