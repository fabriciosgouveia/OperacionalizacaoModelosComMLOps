import pandas as pd
import joblib


def load_model(path='models/best_model.joblib'):
    return joblib.load(path)


def predict_single(data: dict, model_path='models/best_model.joblib'):
    model       = load_model(model_path)
    df          = pd.DataFrame([data])
    prediction  = model.predict(df)[0]
    probability = model.predict_proba(df)[0][1]
    risk        = 'ALTO' if probability > 0.7 else 'MODERADO' if probability > 0.3 else 'BAIXO'
    return {
        'prediction':     int(prediction),
        'probability':    round(float(probability), 4),
        'risk_level':     risk,
        'recommendation': {
            'ALTO':     'Nao aprovar ou analisar manualmente',
            'MODERADO': 'Aprovar com monitoramento rigoroso',
            'BAIXO':    'Aprovar normalmente',
        }[risk]
    }


def predict_batch(df: pd.DataFrame, model_path='models/best_model.joblib'):
    model         = load_model(model_path)
    predictions   = model.predict(df)
    probabilities = model.predict_proba(df)[:, 1]
    result_df = pd.DataFrame({
        'prediction':  predictions,
        'probability': probabilities,
        'risk_level':  [
            'ALTO' if p > 0.7 else 'MODERADO' if p > 0.3 else 'BAIXO'
            for p in probabilities
        ]
    })
    return result_df


if __name__ == '__main__':
    sample = {
        'LIMIT_BAL': 20000, 'SEX': 2, 'EDUCATION': 2, 'MARRIAGE': 1,
        'AGE': 24, 'PAY_0': 2, 'PAY_2': 2, 'PAY_3': -1, 'PAY_4': -1,
        'PAY_5': -2, 'PAY_6': -2, 'BILL_AMT1': 3913, 'BILL_AMT2': 3102,
        'BILL_AMT3': 689, 'BILL_AMT4': 0, 'BILL_AMT5': 0, 'BILL_AMT6': 0,
        'PAY_AMT1': 0, 'PAY_AMT2': 689, 'PAY_AMT3': 0,
        'PAY_AMT4': 0, 'PAY_AMT5': 0, 'PAY_AMT6': 0
    }
    print(predict_single(sample))
