import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import os
import mlflow
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, ConfusionMatrixDisplay,
    roc_curve, auc
)


def print_full_report(y_true, y_pred, model_name):
    print(f'\n{"="*60}')
    print(f'{model_name:^60}')
    print('='*60)
    print(f'Accuracy : {accuracy_score(y_true, y_pred):.4f}')
    print(f'Precision: {precision_score(y_true, y_pred, zero_division=0):.4f}')
    print(f'Recall   : {recall_score(y_true, y_pred, zero_division=0):.4f}')
    print(f'F1-Score : {f1_score(y_true, y_pred, zero_division=0):.4f}')
    print(classification_report(y_true, y_pred,
          target_names=['Nao Default', 'Default'], zero_division=0))


def plot_confusion_matrix(y_true, y_pred, model_name, save=True):
    os.makedirs('results', exist_ok=True)
    cm   = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(cm, display_labels=['Nao Default', 'Default'])
    disp.plot(cmap='Blues')
    plt.title(f'{model_name} - Matriz de Confusao')
    plt.tight_layout()
    if save:
        path = f'results/cm_{model_name.lower().replace(" ", "_")}.png'
        plt.savefig(path)
        try:
            mlflow.log_artifact(path)
        except Exception:
            pass
    plt.show()


def plot_roc_curve(model, X_test, y_test, model_name, save=True):
    if not hasattr(model, 'predict_proba'):
        return
    os.makedirs('results', exist_ok=True)
    y_prob      = model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc     = auc(fpr, tpr)
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, lw=2, label=f'AUC = {roc_auc:.4f}')
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'{model_name} - ROC Curve')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    if save:
        path = f'results/roc_{model_name.lower().replace(" ", "_")}.png'
        plt.savefig(path)
        try:
            mlflow.log_artifact(path)
        except Exception:
            pass
    plt.show()
    return roc_auc


def plot_model_comparison(results_csv='results/model_comparison.csv'):
    df      = pd.read_csv(results_csv, index_col=0)
    df      = df.sort_values('f1_score', ascending=False)
    metrics = ['accuracy', 'precision', 'recall', 'f1_score']
    colors  = plt.cm.Set2(np.linspace(0, 1, len(df)))
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    for idx, metric in enumerate(metrics):
        ax   = axes[idx // 2, idx % 2]
        bars = ax.bar(df.index, df[metric], color=colors)
        ax.set_title(metric.replace('_', ' ').title())
        ax.set_ylim([0, 1])
        ax.set_xticklabels(df.index, rotation=20, ha='right')
        ax.grid(axis='y', alpha=0.3)
        for bar, v in zip(bars, df[metric]):
            ax.text(bar.get_x() + bar.get_width()/2,
                    v + 0.01, f'{v:.3f}', ha='center', fontsize=9)
    plt.suptitle('Comparacao Final - Todos os Modelos', fontsize=14)
    plt.tight_layout()
    os.makedirs('results', exist_ok=True)
    plt.savefig('results/model_comparison.png')
    plt.show()
