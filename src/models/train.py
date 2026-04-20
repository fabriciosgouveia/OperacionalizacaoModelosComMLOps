import sys
from pathlib import Path

# ── Garante que a raiz do projeto está no sys.path ──────────────────────────
ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


import yaml
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import Perceptron
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import joblib
import logging
from pathlib import Path
from src.data.preprocess import build_preprocessor, load_preprocessing_config

# ── Garante que a raiz do projeto está no sys.path ──────────────────────────
ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.data.preprocess import build_preprocessor

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s"
)
logger = logging.getLogger("train")

# ── Carregar configurações ───────────────────────────────────────────────────
def load_configs():
    with open(ROOT_DIR / "config" / "params.yaml", "r", encoding="utf-8") as f:
        params = yaml.safe_load(f)
    with open(ROOT_DIR / "config" / "data.yaml", "r", encoding="utf-8") as f:
        data_cfg = yaml.safe_load(f)
    with open(ROOT_DIR / "config" / "pipeline.yaml", "r", encoding="utf-8") as f:
        pipeline_cfg = yaml.safe_load(f)
    return params, data_cfg, pipeline_cfg

# ── Carregar dados ───────────────────────────────────────────────────────────
def prepare_data(pipeline_cfg, data_cfg):
    processed_path = (
        ROOT_DIR
        / pipeline_cfg["paths"]["processed_data_dir"]
        / pipeline_cfg["paths"]["processed_filename"]
    )
    logger.info(f" Lendo dados de: {processed_path}")
    df = pd.read_csv(processed_path)

    target = data_cfg["target_column"]
    X = df.drop(columns=[target])
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )
    logger.info(f" Treino: {X_train.shape} | Teste: {X_test.shape}")
    return X_train, X_test, y_train, y_test

# ── Definir modelos e hiperparâmetros ────────────────────────────────────────
def get_models(random_seed):
    return [
        (
            "random_forest",
            RandomForestClassifier(random_state=random_seed),
            {
                "classifier__n_estimators":    [100, 200, 300],
                "classifier__max_depth":        [5, 10, 15, None],
                "classifier__min_samples_split":[2, 5, 10],
                "classifier__min_samples_leaf": [1, 2, 4],
            }
        ),
        (
            "decision_tree",
            DecisionTreeClassifier(random_state=random_seed),
            {
                "classifier__max_depth":         [5, 10, 15, None],
                "classifier__min_samples_split":  [2, 5, 10],
                "classifier__min_samples_leaf":   [1, 2, 4],
            }
        ),
        (
            "knn",
            KNeighborsClassifier(),
            {
                "classifier__n_neighbors": [3, 5, 7, 11],
                "classifier__weights":     ["uniform", "distance"],
            }
        ),
    ]

# ── Treinar um modelo ────────────────────────────────────────────────────────
def train_model(pipeline, param_dist, X_train, y_train, cv):
    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=param_dist,
        n_iter=10,
        scoring="f1",
        cv=cv,
        n_jobs=1,
        random_state=42,
        verbose=1
    )
    search.fit(X_train, y_train)
    return search

# ── Main ─────────────────────────────────────────────────────────────────────
def main():
    params, data_cfg, pipeline_cfg = load_configs()

    # Dados
    X_train, X_test, y_train, y_test = prepare_data(pipeline_cfg, data_cfg)

    # Pré-processador
    preprocessing_config = load_preprocessing_config(
    str(ROOT_DIR / "config" / "preprocessing.yaml")
   )

# Chamar com os 3 argumentos que a função exige
    preprocessor = build_preprocessor(
    config          = preprocessing_config,
    categorical_cols= data_cfg["categorical_columns"],
    numeric_cols    = data_cfg["numeric_columns"]
    )
    # MLflow
    mlflow.set_tracking_uri(pipeline_cfg["tracking_uri"])
    mlflow.set_experiment(pipeline_cfg["experiment_name"])

    # Validação cruzada
    cv = StratifiedKFold(
        n_splits=params["cv_folds"],
        shuffle=True,
        random_state=params["random_seed"]
    )

    best_model  = None
    best_score  = 0
    results     = []

    for model_name, classifier, param_dist in get_models(params["random_seed"]):
        logger.info(f"\n Treinando: {model_name}")

        # Pipeline: preprocessor + classifier
        pipeline = Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("classifier",   classifier)
        ])

        with mlflow.start_run(run_name=f"{model_name}_experiment"):
            mlflow.log_param("model", model_name)

            # Treinar
            search = train_model(pipeline, param_dist, X_train, y_train, cv)

            # Avaliar
            y_pred    = search.predict(X_test)
            test_f1   = f1_score(y_test, y_pred)
            test_acc  = accuracy_score(y_test, y_pred)
            test_prec = precision_score(y_test, y_pred)
            test_rec  = recall_score(y_test, y_pred)

            # Log MLflow
            mlflow.log_params(search.best_params_)
            mlflow.log_metric("cv_best_f1",      search.best_score_)
            mlflow.log_metric("test_f1",          test_f1)
            mlflow.log_metric("test_accuracy",    test_acc)
            mlflow.log_metric("test_precision",   test_prec)
            mlflow.log_metric("test_recall",      test_rec)
            mlflow.sklearn.log_model(search.best_estimator_, "model")

            logger.info(f"   CV F1   : {search.best_score_:.4f}")
            logger.info(f"   Test F1 : {test_f1:.4f}")
            logger.info(f"   Accuracy: {test_acc:.4f}")

            results.append({
                "model":     model_name,
                "cv_f1":     search.best_score_,
                "test_f1":   test_f1,
                "precision": test_prec,
                "recall":    test_rec,
                "accuracy":  test_acc,
            })

            # Melhor modelo
            if test_f1 > best_score:
                best_score = test_f1
                best_model = search.best_estimator_

    # Salvar comparação
    results_dir = ROOT_DIR / pipeline_cfg["artifacts"]["results_dir"]
    results_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(results_dir / "model_comparison.csv", index=False)
    logger.info(f"\nComparação salva em: {results_dir / 'model_comparison.csv'}")

    # Salvar melhor modelo
    if best_model:
        model_dir = ROOT_DIR / pipeline_cfg["artifacts"]["model_dir"]
        model_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(best_model, model_dir / "best_model.joblib")
        logger.info(f" Melhor modelo salvo: {model_dir / 'best_model.joblib'}")
        logger.info(f"   Score F1: {best_score:.4f}")

if __name__ == "__main__":
    main()