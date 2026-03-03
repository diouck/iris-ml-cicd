"""
Flow Prefect — Orchestration du pipeline ML IRIS.
- Chaque étape est un @task Prefect
- Le flow enchaîne les tâches avec gestion d'erreurs
- Peut être schedulé via Prefect Server/Cloud
"""
import subprocess
import sys
from prefect import flow, task, get_run_logger


def run_script(script_path: str) -> str:
    """Execute un script Python et retourne la sortie."""
    import os as _os
    env = _os.environ.copy()
    env["PYTHONUTF8"] = "1"
    result = subprocess.run(
        [sys.executable, script_path],
        capture_output=True,
        text=True,
        env=env,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"ERREUR dans {script_path}:\n"
            f"STDOUT: {result.stdout}\n"
            f"STDERR: {result.stderr}"
        )
    return result.stdout


# ---- Tasks ----

@task(name="load-data", retries=1, retry_delay_seconds=10)
def task_load_data():
    logger = get_run_logger()
    output = run_script("src/load_data.py")
    logger.info(output)
    return True


@task(name="preprocess", retries=1)
def task_preprocess():
    logger = get_run_logger()
    output = run_script("src/preprocess.py")
    logger.info(output)
    return True


@task(name="train", retries=1)
def task_train():
    logger = get_run_logger()
    output = run_script("src/train.py")
    logger.info(output)
    return True


@task(name="evaluate", retries=1)
def task_evaluate():
    logger = get_run_logger()
    output = run_script("src/evaluate.py")
    logger.info(output)
    return True


@task(name="detect-drift", retries=1)
def task_detect_drift():
    logger = get_run_logger()
    try:
        output = run_script("src/detect_drift.py")
        logger.info(output)
        return {"drift_detected": False, "output": output}
    except RuntimeError as e:
        # Le script retourne exit(1) si drift détecté
        logger.warning(f"ATTENTION: Drift detecte : {e}")
        return {"drift_detected": True, "output": str(e)}


@task(name="run-data-tests")
def task_run_data_tests():
    logger = get_run_logger()
    import os as _os
    env = _os.environ.copy()
    env["PYTHONUTF8"] = "1"
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/test_data.py", "-v", "--tb=short"],
        capture_output=True,
        text=True,
        env=env,
    )
    logger.info(result.stdout)
    if result.returncode != 0:
        logger.error(result.stderr)
        raise RuntimeError("ERREUR: Tests data echoues")
    return True


@task(name="run-model-tests")
def task_run_model_tests():
    logger = get_run_logger()
    import os as _os
    env = _os.environ.copy()
    env["PYTHONUTF8"] = "1"
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/test_model.py", "-v", "--tb=short"],
        capture_output=True,
        text=True,
        env=env,
    )
    logger.info(result.stdout)
    if result.returncode != 0:
        logger.error(result.stderr)
        raise RuntimeError("ERREUR: Tests modele echoues")
    return True


# ---- Flow Principal ----

@flow(name="iris-ml-pipeline", log_prints=True)
def iris_ml_pipeline(run_tests: bool = True, check_drift: bool = True):
    """
    Pipeline ML complet pour IRIS.

    Args:
        run_tests: Executer les tests de qualite
        check_drift: Verifier le data drift
    """
    logger = get_run_logger()
    logger.info("Demarrage du pipeline IRIS ML")

    # Etape 1 : Charger les donnees
    task_load_data()

    # Etape 2 : Pretraiter
    task_preprocess()

    # Tests de qualite DATA (avant train, les donnees doivent etre OK)
    if run_tests:
        task_run_data_tests()

    # Etape 3 : Entrainer
    task_train()

    # Etape 4 : Evaluer
    task_evaluate()

    # Tests de qualite MODELE (apres evaluate, le modele et metriques existent)
    if run_tests:
        task_run_model_tests()

    # Etape 5 : Detecter le drift
    if check_drift:
        drift_result = task_detect_drift()
        if drift_result["drift_detected"]:
            logger.warning("ATTENTION: Drift detecte ! Considerer un re-entrainement.")
        else:
            logger.info("OK -- Pas de drift detecte.")

    logger.info("Pipeline termine avec succes !")


# ---- Scheduling (optionnel) ----

if __name__ == "__main__":
    # Exécution directe
    iris_ml_pipeline(run_tests=True, check_drift=True)

    # Pour scheduler (décommenter si Prefect Server tourne) :
    # from prefect.deployments import Deployment
    # from prefect.server.schemas.schedules import IntervalSchedule
    # from datetime import timedelta
    #
    # deployment = Deployment.build_from_flow(
    #     flow=iris_ml_pipeline,
    #     name="iris-scheduled",
    #     schedule=IntervalSchedule(interval=timedelta(minutes=60)),
    #     work_queue_name="default",
    # )
    # deployment.apply()