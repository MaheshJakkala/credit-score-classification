"""
utils.py
--------
Visualization and evaluation helpers for Credit Score Classification.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix

CLASS_NAMES = ['Poor', 'Good', 'Standard']


def plot_class_distribution(y, title: str = "Credit Score Distribution"):
    """Bar chart of target class counts."""
    labels = {0: 'Poor', 1: 'Good', 2: 'Standard'}
    counts = pd.Series(y).map(labels).value_counts()

    plt.figure(figsize=(7, 5))
    sns.barplot(x=counts.index, y=counts.values, palette='coolwarm')
    plt.title(title)
    plt.xlabel('Credit Score')
    plt.ylabel('Count')
    for i, v in enumerate(counts.values):
        plt.text(i, v + 100, f'{v:,}', ha='center', fontsize=10)
    plt.tight_layout()
    plt.show()


def plot_correlation_heatmap(df_numerical, figsize=(18, 18)):
    """Annotated heatmap for all numerical features."""
    plt.figure(figsize=figsize)
    sns.heatmap(df_numerical.corr(), annot=True, fmt='.2f', cmap='coolwarm')
    plt.title('Feature Correlation Heatmap')
    plt.tight_layout()
    plt.show()


def plot_confusion_matrix(model, X_test, y_test, model_name: str = 'Model'):
    """Styled confusion matrix for a fitted classifier."""
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(7, 6))
    sns.heatmap(
        cm, annot=True, fmt='d', cmap='Blues',
        xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES
    )
    plt.title(f'Confusion Matrix — {model_name}')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.tight_layout()
    plt.show()


def plot_model_comparison(results_df: pd.DataFrame):
    """Horizontal bar chart comparing model accuracies."""
    plt.figure(figsize=(9, 5))
    colors = sns.color_palette('RdYlGn', len(results_df))
    bars = plt.barh(results_df['Model'], results_df['Accuracy (%)'], color=colors)
    plt.xlabel('Accuracy (%)')
    plt.title('Model Accuracy Comparison')
    plt.xlim(60, 100)
    for bar, val in zip(bars, results_df['Accuracy (%)']):
        plt.text(val + 0.2, bar.get_y() + bar.get_height() / 2,
                 f'{val:.2f}%', va='center', fontsize=10)
    plt.tight_layout()
    plt.show()


def print_full_report(model, X_test, y_test, model_name: str = 'Model'):
    """Print classification report + confusion matrix to console."""
    y_pred = model.predict(X_test)
    print(f"\n{'='*55}")
    print(f"  {model_name} — Evaluation Report")
    print(f"{'='*55}")
    print(classification_report(y_test, y_pred, target_names=CLASS_NAMES))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))


def plot_feature_importance(model, feature_names, top_n: int = 15, model_name: str = 'Model'):
    """
    Plot feature importances for tree-based models.
    Works with RandomForest, XGBoost, and CatBoost
    (all expose .feature_importances_).
    """
    if not hasattr(model, 'feature_importances_'):
        print(f"{model_name} does not expose feature_importances_")
        return

    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1][:top_n]
    top_features = np.array(feature_names)[indices]
    top_importances = importances[indices]

    plt.figure(figsize=(10, 6))
    sns.barplot(x=top_importances, y=top_features, palette='viridis')
    plt.title(f'Top {top_n} Feature Importances — {model_name}')
    plt.xlabel('Importance Score')
    plt.tight_layout()
    plt.show()
