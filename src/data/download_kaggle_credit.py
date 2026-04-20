# src/data/download_kaggle_credit.py

import os
import subprocess
from pathlib import Path

# ============================================================
# TOKEN 
# ============================================================
os.environ["KAGGLE_API_TOKEN"] = "KGAT_bd1bac6555c70ab0f20d24fe71cfecec"

DATASET_SLUG = "uciml/default-of-credit-card-clients-dataset"
RAW_DIR      = Path("data/raw")

def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    csv_path = RAW_DIR / "UCI_Credit_Card.csv"
    if csv_path.exists():
        print(f" Dataset já existe: {csv_path}")
        return

    print(" Baixando dataset do Kaggle...")
    result = subprocess.run([
        "kaggle", "datasets", "download",
        "-d", DATASET_SLUG,
        "-p", str(RAW_DIR),
        "--unzip"
    ])

    if result.returncode != 0:
        raise RuntimeError(" Erro no download.")

    if csv_path.exists():
        print(f"Salvo em: {csv_path}")
        verify(csv_path)
    else:
        print(" Arquivos em data/raw:")
        for f in RAW_DIR.iterdir():
            print(f"   - {f.name}")


def verify(path):
    import pandas as pd
    df = pd.read_csv(path)
    print(f" Shape : {df.shape}")
    print(f" Colunas: {list(df.columns)}")


if __name__ == "__main__":
    main()