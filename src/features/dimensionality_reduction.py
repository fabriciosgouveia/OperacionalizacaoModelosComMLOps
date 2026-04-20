import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
import mlflow
import time
import os
import warnings
warnings.filterwarnings('ignore')


def apply_pca(X_train, X_test, n_components=0.95):
    pca         = PCA(n_components=n_components, random_state=42)
    X_train_pca = pca.fit_transform(X_train)
    X_test_pca  = pca.transform(X_test)
    print(f'✅ PCA: {X_train.shape[1]} → {X_train_pca.shape[1]} componentes')
    print(f'📊 Variancia explicada: {pca.explained_variance_ratio_.sum():.2%}')
    return X_train_pca, X_test_pca, pca


def apply_lda(X_train, X_test, y_train, n_components=1):
    lda         = LDA(n_components=n_components)
    X_train_lda = lda.fit_transform(X_train, y_train)
    X_test_lda  = lda.transform(X_test)
    print(f'✅ LDA: {X_train.shape[1]} → {X_train_lda.shape[1]} componentes')
    return X_train_lda, X_test_lda, lda


def plot_pca_variance(pca, save_path='results/pca_variance.png'):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    cumvar = np.cumsum(pca.explained_variance_ratio_)
    plt.figure(figsize=(10, 5))
    plt.plot(range(1, len(cumvar) + 1), cumvar, 'bo-', linewidth=2)
    plt.axhline(y=0.95, color='r', linestyle='--', label='95% variancia')
    plt.axhline(y=0.90, color='g', linestyle='--', label='90% variancia')
    plt.xlabel('Numero de Componentes')
    plt.ylabel('Variancia Acumulada')
    plt.title('PCA - Variancia Acumulada')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.show()


def plot_lda_distribution(X_lda, y, save_path='results/lda_distribution.png'):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.figure(figsize=(10, 5))
    plt.hist(X_lda[y == 0], bins=50, alpha=0.6, label='Nao Default', color='green')
    plt.hist(X_lda[y == 1], bins=50, alpha=0.6, label='Default',     color='red')
    plt.xlabel('Componente LDA')
    plt.ylabel('Frequencia')
    plt.title('LDA - Distribuicao das Classes')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.show()


def analyze_dimensionality_impact(X_train, X_test, y_train, y_test):
    results = []

    def evaluate(X_tr, X_te, name):
        t0  = time.time()
        clf = RandomForestClassifier(n_estimators=100, random_state=42)
        clf.fit(X_tr, y_train)
        train_t = time.time() - t0
        t0      = time.time()
        y_pred  = clf.predict(X_te)
        inf_t   = time.time() - t0
        return {
            'method':           name,
            'n_features':       X_tr.shape[1],
            'f1_score':         round(f1_score(y_test, y_pred, zero_division=0), 4),
            'training_time_s':  round(train_t, 3),
            'inference_time_s': round(inf_t, 6),
        }

    results.append(evaluate(X_train, X_test, 'Baseline'))
    X_tr_pca, X_te_pca, pca = apply_pca(X_train, X_test)
    results.append(evaluate(X_tr_pca, X_te_pca, 'PCA_95pct'))
    X_tr_lda, X_te_lda, lda = apply_lda(X_train, X_test, y_train)
    results.append(evaluate(X_tr_lda, X_te_lda, 'LDA'))

    df = pd.DataFrame(results)
    print('\n' + '='*60)
    print('📊 IMPACTO DA REDUCAO DE DIMENSIONALIDADE')
    print('='*60)
    print(df.to_string(index=False))

    os.makedirs('results', exist_ok=True)
    df.to_csv('results/dimensionality_impact.csv', index=False)

    with mlflow.start_run(run_name='Dimensionality_Reduction'):
        for _, row in df.iterrows():
            n = row['method']
            mlflow.log_metric(f'{n}_f1',         row['f1_score'])
            mlflow.log_metric(f'{n}_train_time',  row['training_time_s'])
            mlflow.log_metric(f'{n}_n_features',  row['n_features'])
        mlflow.log_artifact('results/dimensionality_impact.csv')

    return df, pca, lda
