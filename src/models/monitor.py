import pandas as pd
import numpy as np
from scipy import stats
import joblib
import logging
from datetime import datetime

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def load_reference_data():
    """Carrega dados de referência (usados no treino)."""
    return pd.read_csv("data/processed/processed.csv")

def detect_data_drift(reference_df, current_df, threshold=0.05):
    """Detecta drift de dados usando KS-test."""
    drift_report = {}

    for col in reference_df.columns:
        if reference_df[col].dtype in ['float64', 'int64']:
            ks_stat, p_value = stats.ks_2samp(
                reference_df[col].dropna(),
                current_df[col].dropna()
            )

            drift_report[col] = {
                'ks_statistic': ks_stat,
                'p_value': p_value,
                'drift_detected': p_value < threshold
            }

            if p_value < threshold:
                logger.warning(f"Drift detectado na coluna {col}: p={p_value:.4f}")

    return drift_report

def detect_concept_drift(y_true, y_pred, baseline_f1, threshold=0.05):
    """Detecta concept drift comparando F1 atual com baseline."""
    from sklearn.metrics import f1_score

    current_f1 = f1_score(y_true, y_pred, zero_division=0)
    drop = baseline_f1 - current_f1

    if drop > threshold:
        logger.warning(f"Concept drift detectado! F1 caiu {drop:.2%}")
        return True, drop
    else:
        logger.info(f"Sem concept drift significativo. F1 atual: {current_f1:.4f}")
        return False, drop

def main():
    # Carregar dados de referência
    reference_df = load_reference_data()

    # Simular dados atuais (na prática, viriam de produção)
    current_df = reference_df.sample(frac=0.1, random_state=42)

    # Detectar data drift
    logger.info("Verificando data drift...")
    drift_report = detect_data_drift(reference_df, current_df)

    # Salvar relatório
    drift_df = pd.DataFrame(drift_report).T
    drift_df.to_csv("results/drift_report.csv")
    logger.info(f"Relatório de drift salvo em results/drift_report.csv")

    # Detectar concept drift (simulação)
    logger.info("Verificando concept drift...")
    # Em produção, y_true viria de labels observadas, y_pred do modelo
    # Aqui simulamos
    y_true = current_df['default'] if 'default' in current_df.columns else None
    if y_true is not None:
        model = joblib.load("models/best_model.joblib")
        X_current = current_df.drop(columns=['default'], errors='ignore')
        y_pred = model.predict(X_current)

        baseline_f1 = 0.50  # F1 do modelo no treino
        drift_detected, drop = detect_concept_drift(y_true, y_pred, baseline_f1)

        if drift_detected:
            logger.warning(f"Recomendação: considerar re-treinar o modelo")

if __name__ == "__main__":
    main()