import pandas as pd
import numpy as np
import yaml
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

def load_config(config_path="config/data.yaml"):
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config

def load_raw_data(filepath):
    """Carrega dados brutos do CSV ou Excel."""
    if filepath.endswith('.csv'):
        df = pd.read_csv(filepath)
    elif filepath.endswith(('.xls', '.xlsx')):
        df = pd.read_excel(filepath, header=1)
    else:
        raise ValueError("Formato de arquivo não suportado. Use .csv ou .xlsx")

    # Renomear coluna target se necessário
    if 'default.payment.next.month' in df.columns:
        df = df.rename(columns={'default.payment.next.month': 'default'})
    elif 'default payment next month' in df.columns:
        df = df.rename(columns={'default payment next month': 'default'})

    return df

def diagnose_data(df, config):
    """Realiza diagnóstico básico dos dados."""
    logger.info(f"Shape: {df.shape}")
    logger.info(f"Colunas: {df.columns.tolist()}")

    # Verificar valores ausentes
    missing = df.isnull().sum()
    if missing.sum() > 0:
        logger.warning(f"Valores ausentes encontrados:\n{missing[missing > 0]}")
    else:
        logger.info("Nenhum valor ausente encontrado.")

    # Distribuição da target
    target_col = config['target_column']
    if target_col in df.columns:
        dist = df[target_col].value_counts(normalize=True)
        logger.info(f"Distribuição da target:\n{dist}")

    return df

def save_processed_data(df, output_path="data/processed/processed.csv"):
    """Salva dados processados."""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    logger.info(f"Dados processados salvos em {output_path}")

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    config = load_config()

    # Carregar dados (ajustar caminho conforme necessário)
    df = load_raw_data("data/raw/default_of_credit_card_clients.xls")

    # Diagnóstico
    df = diagnose_data(df, config)

    # Salvar dados processados
    save_processed_data(df)