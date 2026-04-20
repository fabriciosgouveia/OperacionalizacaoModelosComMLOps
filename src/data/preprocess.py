import yaml
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

def load_preprocessing_config(config_path="config/preprocessing.yaml"):
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config

def build_preprocessor(config, categorical_cols, numeric_cols):
    """Constrói o pipeline de pré-processamento."""
    imputation = config['imputation']
    scaling = config['scaling']
    encoding = config['encoding']

    numeric_transformer = Pipeline(steps=[
        ('simple_imputer', SimpleImputer(strategy=imputation['numeric_strategy'])),
        ('knn_imputer', KNNImputer(n_neighbors=imputation['knn_neighbors'])),
        ('scaler', StandardScaler() if scaling['method'] == 'standard' else None)
    ])

    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy=imputation['categorical_strategy'])),
        ('onehot', OneHotEncoder(
            drop='first' if encoding['drop_first'] else None,
            handle_unknown=encoding['handle_unknown']
        ))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_cols),
            ('cat', categorical_transformer, categorical_cols)
        ],
        remainder='passthrough'
    )

    return preprocessor

if __name__ == "__main__":
    # Exemplo de uso
    config = load_preprocessing_config()
    categorical_cols = ['SEX', 'EDUCATION', 'MARRIAGE']
    numeric_cols = ['LIMIT_BAL', 'AGE', 'PAY_0', 'PAY_2', 'PAY_3', 'PAY_4', 
                    'PAY_5', 'PAY_6', 'BILL_AMT1', 'BILL_AMT2', 'BILL_AMT3', 
                    'BILL_AMT4', 'BILL_AMT5', 'BILL_AMT6', 'PAY_AMT1', 
                    'PAY_AMT2', 'PAY_AMT3', 'PAY_AMT4', 'PAY_AMT5', 'PAY_AMT6']

    preprocessor = build_preprocessor(config, categorical_cols, numeric_cols)
    print("Pré-processador construído com sucesso!")