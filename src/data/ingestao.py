# %%
# Pipeline de ingestão — download do Kaggle e conversão para CSV processado.
# Toda configuração está em config/data.yaml e config/pipeline.yaml.

import sys
from pathlib import Path

# ── Garante que a raiz do projeto está no sys.path ──────────────────────────
ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

# %%
import os
import subprocess
import pandas as pd
import yaml
import logging
from datetime import datetime

# ── Logger ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
logger = logging.getLogger("ingestao")

# %%
# ── Carregar configurações ───────────────────────────────────────────────────
def load_configs():
    with open(ROOT_DIR / "config" / "pipeline.yaml", "r") as f:
        pipeline_cfg = yaml.safe_load(f)
    with open(ROOT_DIR / "config" / "data.yaml", "r") as f:
        data_cfg = yaml.safe_load(f)
    return pipeline_cfg, data_cfg

pipeline_cfg, data_cfg = load_configs()

# %%
# ── Caminhos ─────────────────────────────────────────────────────────────────
RAW_DIR       = ROOT_DIR / pipeline_cfg["paths"]["raw_data_dir"]
PROCESSED_DIR = ROOT_DIR / pipeline_cfg["paths"]["processed_data_dir"]
RAW_FILE      = RAW_DIR  / "UCI_Credit_Card.csv"
PROCESSED_FILE = PROCESSED_DIR / pipeline_cfg["paths"]["processed_filename"]

RAW_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# %%
# ── Step 1: Download do Kaggle ────────────────────────────────────────────────
def run_download():
    skip = pipeline_cfg["execution"]["skip_download_if_exists"]

    if skip and RAW_FILE.exists():
        logger.info(f"  Dataset já existe — pulando download: {RAW_FILE}")
        return

    logger.info("🚀 Iniciando download do Kaggle...")

    token = os.getenv("KAGGLE_API_TOKEN")
    if not token:
        raise RuntimeError(
            "  KAGGLE_API_TOKEN não definido.\n"
            "   No PowerShell: $env:KAGGLE_API_TOKEN = 'seu_token_aqui'"
        )

    result = subprocess.run([
        "kaggle", "datasets", "download",
        "-d", "uciml/default-of-credit-card-clients-dataset",
        "-p", str(RAW_DIR),
        "--unzip"
    ])

    if result.returncode != 0:
        raise RuntimeError("Erro no download. Verifique o token do Kaggle.")

    logger.info(f" Download concluído: {RAW_FILE}")

run_download()

# %%
# ── Step 2: Carregar dados brutos ────────────────────────────────────────────
def run_load():
    logger.info(" Carregando dados brutos...")
    df = pd.read_csv(RAW_FILE)
    logger.info(f" Shape bruto: {df.shape}")
    logger.info(f" Colunas: {df.columns.tolist()}")
    return df

df_raw = run_load()

# %%
# ── Step 3: Renomear colunas ─────────────────────────────────────────────────
def run_rename(df):
    logger.info(" Renomeando colunas...")

    rename_map = data_cfg.get("column_rename", {})
    if rename_map:
        df = df.rename(columns=rename_map)
        logger.info(f"   Colunas renomeadas: {rename_map}")

    # Renomear target se necessário
    if "default.payment.next.month" in df.columns:
        df = df.rename(columns={"default.payment.next.month": "default"})
        logger.info("   Target renomeada: default.payment.next.month → default")

    # Remover coluna ID se existir
    if "ID" in df.columns:
        df = df.drop(columns=["ID"])
        logger.info("   Coluna ID removida.")

    return df

df_renamed = run_rename(df_raw)

# %%
# ── Step 4: Diagnóstico básico ───────────────────────────────────────────────
def run_diagnose(df):
    logger.info(" Diagnóstico do dataset...")

    # Valores ausentes
    missing = df.isnull().sum()
    if missing.sum() > 0:
        logger.warning(f"  Valores ausentes:\n{missing[missing > 0]}")
    else:
        logger.info("   Sem valores ausentes.")

    # Distribuição da target
    if "default" in df.columns:
        dist = df["default"].value_counts(normalize=True)
        logger.info(
            f"   Distribuição target:\n"
            f"   Adimplente  (0): {dist.get(0, 0):.2%}\n"
            f"   Inadimplente(1): {dist.get(1, 0):.2%}"
        )

    # Tipos
    logger.info(f"   Tipos de dados:\n{df.dtypes.value_counts().to_dict()}")

    return df

df_diagnosed = run_diagnose(df_renamed)

# %%
# ── Step 5: Salvar dados processados ─────────────────────────────────────────
def run_save(df):
    skip = pipeline_cfg["execution"]["skip_ingest_if_exists"]

    if skip and PROCESSED_FILE.exists():
        logger.info(f" Arquivo já existe — pulando salvamento: {PROCESSED_FILE}")
        return

    logger.info(f"Salvando dados processados em: {PROCESSED_FILE}")
    df.to_csv(PROCESSED_FILE, index=False)
    logger.info(f" Salvo com sucesso! Shape final: {df.shape}")

run_save(df_diagnosed)

# %%
logger.info(" Pipeline de ingestão concluído com sucesso!")
logger.info(f"   Raw      → {RAW_FILE}")
logger.info(f"   Processed→ {PROCESSED_FILE}")