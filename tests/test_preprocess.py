import pytest
import pandas as pd
import sys, os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.data.preprocess import create_preprocessing_pipeline


def make_sample_df():
    return pd.DataFrame({
        'LIMIT_BAL': [20000, 30000, 50000],
        'AGE': [25, 35, 45],
        'PAY_0': [0, 1, -1], 'PAY_2': [0, 0, -1],
        'PAY_3': [0, 0, -1], 'PAY_4': [0, 0, -1],
        'PAY_5': [0, 0, -1], 'PAY_6': [0, 0, -1],
        'BILL_AMT1': [1000, 2000, 500], 'BILL_AMT2': [1000, 2000, 500],
        'BILL_AMT3': [1000, 2000, 500], 'BILL_AMT4': [1000, 2000, 500],
        'BILL_AMT5': [1000, 2000, 500], 'BILL_AMT6': [1000, 2000, 500],
        'PAY_AMT1': [500, 1000, 250], 'PAY_AMT2': [500, 1000, 250],
        'PAY_AMT3': [500, 1000, 250], 'PAY_AMT4': [500, 1000, 250],
        'PAY_AMT5': [500, 1000, 250], 'PAY_AMT6': [500, 1000, 250],
        'SEX': [1, 2, 1], 'EDUCATION': [2, 1, 3], 'MARRIAGE': [1, 2, 1],
    })


def test_pipeline_creation():
    pipeline = create_preprocessing_pipeline()
    assert pipeline is not None


def test_pipeline_fit_transform():
    pipeline = create_preprocessing_pipeline()
    X        = make_sample_df()
    X_out    = pipeline.fit_transform(X)
    assert X_out is not None
    assert X_out.shape[0] == 3
