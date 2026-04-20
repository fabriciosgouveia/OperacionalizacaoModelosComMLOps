import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
import os


def plot_class_distribution(y, save_path='results/class_distribution.png'):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    y.value_counts().plot(kind='bar', ax=axes[0], color=['green', 'red'])
    axes[0].set_title('Contagem de Classes')
    y.value_counts(normalize=True).plot(kind='bar', ax=axes[1], color=['green', 'red'])
    axes[1].set_title('Proporcao de Classes')
    plt.tight_layout()
    plt.savefig(save_path)
    plt.show()


def plot_feature_importance(importance_df, model_name,
                            save_path='results/feature_importance.png'):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    top15 = importance_df.head(15)
    plt.figure(figsize=(12, 8))
    plt.barh(top15['Feature'], top15['Importance'], color='steelblue')
    plt.xlabel('Importancia')
    plt.title(f'Top 15 Features - {model_name}')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig(save_path)
    plt.show()


def plot_correlation_matrix(df, save_path='results/correlation_matrix.png'):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    numeric_df = df.select_dtypes(include=[np.number])
    plt.figure(figsize=(16, 12))
    mask = np.triu(np.ones_like(numeric_df.corr(), dtype=bool))
    sns.heatmap(numeric_df.corr(), mask=mask, annot=False,
                cmap='coolwarm', center=0, linewidths=0.5)
    plt.title('Matriz de Correlacao')
    plt.tight_layout()
    plt.savefig(save_path)
    plt.show()
