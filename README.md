# Projeto de Predicao de Inadimplencia de Cartao de Credito

## Objetivo
Sistema completo de Machine Learning para predicao de inadimplencia,
estruturado como engenharia profissional com MLflow e API de inferencia.

## Estrutura
    projeto_credito_ml/
    ├── data/
    │   ├── raw/
    │   ├── processed/
    │   └── external/
    ├── notebooks/
    │   ├── 01_eda.ipynb
    │   ├── 02_baseline_models.ipynb
    │   └── 03_experiments.ipynb
    ├── src/
    │   ├── data/
    │   ├── features/
    │   ├── models/
    │   ├── visualization/
    │   └── api/
    ├── models/
    ├── results/
    ├── tests/
    ├── config/
    └── mlruns/

## Como usar

### 1. Instalar dependencias
    make install

### 2. Colocar o dataset em:
    data/raw/default_of_credit_card_clients.xls

### 3. Treinar modelos
    make train

### 4. Abrir MLflow UI
    make mlflow

### 5. Iniciar API
    make api
