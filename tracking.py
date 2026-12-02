"""MLflow tracking facade. Only file in the project that imports mlflow."""
import contextlib

from config import (MLFLOW_ENABLED, MLFLOW_EXPERIMENT_ASK, MLFLOW_EXPERIMENT_INGEST,
                    MLFLOW_TRACKING_URI)


def setup():
    if not MLFLOW_ENABLED:
        return
    import mlflow
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.langchain.autolog()


@contextlib.contextmanager
def ingest_run(doc):
    if not MLFLOW_ENABLED:
        yield
        return
    import mlflow
    mlflow.set_experiment(MLFLOW_EXPERIMENT_INGEST)
    with mlflow.start_span(name="ingest") as span:
        span.set_attribute("doc", doc)
        yield


@contextlib.contextmanager
def ask_run(question):
    if not MLFLOW_ENABLED:
        yield
        return
    import mlflow
    mlflow.set_experiment(MLFLOW_EXPERIMENT_ASK)
    with mlflow.start_span(name="ask") as span:
        span.set_attribute("question", question)
        yield
