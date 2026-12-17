"""Train four Iris classifiers, track them in MLflow, and save the winner."""

import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


ROOT = Path(__file__).resolve().parent
APP_DIR = ROOT / "app"
EXPERIMENT_NAME = "iris-model-zoo"
REGISTERED_MODEL_NAME = "IrisModel"
PROJECT_VERSION = "v1.0.0"
RANDOM_STATE = 42


def build_models():
    """Return candidate models in the required comparison order."""
    return {
        "Random Forest": RandomForestClassifier(
            n_estimators=100, random_state=RANDOM_STATE
        ),
        "Logistic Regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=200, random_state=RANDOM_STATE)
        ),
        "SVM": make_pipeline(
            StandardScaler(),
            SVC(C=1.0, kernel="rbf", probability=True, random_state=RANDOM_STATE),
        ),
        "KNN": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
    }


def calculate_metrics(model, x_validation, y_validation):
    """Calculate the metrics used to compare every candidate."""
    predictions = model.predict(x_validation)
    metrics = {
        "accuracy": accuracy_score(y_validation, predictions),
        "f1_macro": f1_score(y_validation, predictions, average="macro", zero_division=0),
        "precision_macro": precision_score(
            y_validation, predictions, average="macro", zero_division=0
        ),
        "recall_macro": recall_score(
            y_validation, predictions, average="macro", zero_division=0
        ),
    }
    try:
        metrics["roc_auc"] = roc_auc_score(
            y_validation,
            model.predict_proba(x_validation),
            multi_class="ovr",
            average="macro",
            labels=model.classes_,
        )
    except (AttributeError, ValueError):
        # A missing value is preferable to a fabricated numeric ROC-AUC score.
        pass
    return predictions, metrics


def log_artifacts(name, model, predictions, y_validation, target_names):
    """Create and log the required per-run files while the MLflow run is active."""
    with TemporaryDirectory(prefix="iris_mlflow_") as temporary_directory:
        artifact_dir = Path(temporary_directory)
        display = ConfusionMatrixDisplay.from_predictions(
            y_validation,
            predictions,
            labels=[0, 1, 2],
            display_labels=target_names,
        )
        display.ax_.set_title(f"{name} - validation")
        plt.tight_layout()
        plt.savefig(artifact_dir / "confusion_matrix.png", dpi=150)
        plt.close()

        report = classification_report(
            y_validation, predictions, target_names=target_names, zero_division=0
        )
        (artifact_dir / "classification_report.txt").write_text(report, encoding="utf-8")
        joblib.dump(model, artifact_dir / "model.joblib")
        mlflow.log_artifacts(str(artifact_dir))


def main():
    # MLflow prints Unicode status messages; CP1251 Windows consoles cannot encode them.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(EXPERIMENT_NAME)

    iris = load_iris()
    x_train, x_validation, y_train, y_validation = train_test_split(
        iris.data,
        iris.target,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=iris.target,
    )

    results = []
    for name, model in build_models().items():
        with mlflow.start_run(run_name=name) as run:
            classifier = model.steps[-1][1] if hasattr(model, "steps") else model
            mlflow.log_params(classifier.get_params(deep=False))
            mlflow.log_params(
                {
                    "model_name": name,
                    "scaling": hasattr(model, "steps"),
                    "split_random_state": RANDOM_STATE,
                    "validation_size": 0.2,
                    "stratified": True,
                }
            )
            mlflow.set_tags(
                {"version": PROJECT_VERSION, "evaluation_split": "validation"}
            )

            model.fit(x_train, y_train)
            predictions, metrics = calculate_metrics(model, x_validation, y_validation)
            mlflow.log_metrics(metrics)
            log_artifacts(name, model, predictions, y_validation, iris.target_names)
            model_info = mlflow.sklearn.log_model(
                model,
                name="model",
                signature=infer_signature(x_train, model.predict(x_train)),
                input_example=x_train[:3],
            )
            results.append((name, model, metrics, run.info.run_id, model_info.model_uri))
            print(f"{name}: F1-macro = {metrics['f1_macro']:.4f}")

    winner = max(results, key=lambda result: result[2]["f1_macro"])
    name, model, metrics, run_id, model_uri = winner
    registered_model = mlflow.register_model(model_uri, REGISTERED_MODEL_NAME)

    APP_DIR.mkdir(exist_ok=True)
    model_path = APP_DIR / "model.joblib"
    metadata_path = APP_DIR / "model_meta.json"
    joblib.dump(model, model_path)
    metadata = {
        "best_model": name,
        "metrics": metrics,
        "mlflow_run_id": run_id,
        "version": PROJECT_VERSION,
        "registry_version": str(registered_model.version),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    reloaded_model = joblib.load(model_path)
    if not (reloaded_model.predict(x_validation) == model.predict(x_validation)).all():
        raise RuntimeError("The saved model does not reproduce the winner's predictions.")

    print(f"Winner: {name}, F1-macro = {metrics['f1_macro']:.4f}")
    print(f"{REGISTERED_MODEL_NAME} registry version: {registered_model.version}")
    print(f"Saved model verified successfully. Winning MLflow run: {run_id}")


if __name__ == "__main__":
    main()
