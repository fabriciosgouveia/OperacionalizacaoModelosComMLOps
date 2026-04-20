import pandas as pd


def create_engineered_features(df):
    df = df.copy()
    pay_cols = [c for c in ['PAY_0','PAY_2','PAY_3','PAY_4','PAY_5','PAY_6'] if c in df.columns]
    if pay_cols:
        df['TOTAL_DELAY'] = df[pay_cols].apply(lambda x: (x > 0).sum(), axis=1)
        df['MAX_DELAY']   = df[pay_cols].max(axis=1)
    bill_cols = [c for c in df.columns if 'BILL_AMT' in c]
    if bill_cols:
        df['AVG_BILL'] = df[bill_cols].mean(axis=1)
        df['MAX_BILL'] = df[bill_cols].max(axis=1)
    pay_amt_cols = [c for c in df.columns if 'PAY_AMT' in c]
    if pay_amt_cols:
        df['AVG_PAYMENT']   = df[pay_amt_cols].mean(axis=1)
        df['TOTAL_PAYMENT'] = df[pay_amt_cols].sum(axis=1)
    if 'AVG_PAYMENT' in df.columns and 'AVG_BILL' in df.columns:
        df['PAYMENT_RATIO'] = df['AVG_PAYMENT'] / (df['AVG_BILL'] + 1)
    if 'LIMIT_BAL' in df.columns and 'AVG_BILL' in df.columns:
        df['LIMIT_UTILIZATION'] = df['AVG_BILL'] / (df['LIMIT_BAL'] + 1)
    print(f'✅ Features criadas. Total: {df.shape[1]} colunas')
    return df
