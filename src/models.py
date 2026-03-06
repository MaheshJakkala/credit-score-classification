"""
models.py
---------
Model training and evaluation for Credit Score Classification.

Three ensemble methods are compared:
  1. Random Forest      — 80% accuracy, macro F1: 0.78
  2. XGBoost            — 76% accuracy, macro F1: 0.74
  3. CatBoost           — 76% accuracy, macro F1: 0.74

Usage:
    from src.models import train_all, compare_models
    results = train_all(x_train, x_test, y_train, y_test)
"""

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, ConfusionMatrixDisplay
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
import matplotlib.pyplot as plt

CLASS_NAMES = ['Poor', 'Good', 'Standard']


def _evaluate(model, X_test, y_test, model_name: str) -> dict:
    """Evaluate a fitted model — print report and return metrics dict."""
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    print(f"\n{'='*55}")
    print(f"  {model_name}")
    print(f"{'='*55}")
    print(classification_report(y_test, y_pred, target_names=CLASS_NAMES))

    disp = ConfusionMatrixDisplay(
        confusion_matrix(y_test, y_pred),
        display_labels=CLASS_NAMES
    )
    fig, ax = plt.subplots(figsize=(6, 5))
    disp.plot(ax=ax, colorbar=False, cmap='Blues')
    ax.set_title(f'Confusion Matrix — {model_name}')
    plt.tight_layout()
    plt.show()

    return {'Model': model_name, 'Accuracy': round(acc * 100, 2)}


def train_random_forest(x_train, x_test, y_train, y_test, random_state: int = 1234):
    """Train default RandomForestClassifier — best performer at 80%."""
    model = RandomForestClassifier(random_state=random_state)
    model.fit(x_train, y_train)
    metrics = _evaluate(model, x_test, y_test, 'Random Forest')
    return model, metrics


def train_xgboost(x_train, x_test, y_train, y_test, random_state: int = 42):
    """Train XGBClassifier with multi:softprob objective."""
    model = XGBClassifier(
        random_state=random_state,
        objective='multi:softprob',
        num_class=3,
        eval_metric='mlogloss',
        use_label_encoder=False
    )
    model.fit(x_train, y_train)
    metrics = _evaluate(model, x_test, y_test, 'XGBoost')
    return model, metrics


def train_catboost(x_train, x_test, y_train, y_test, random_state: int = 42):
    """
    Train CatBoostClassifier.
    CatBoost's auto learning rate (0.098564) and 1000 iterations
    provide a strong baseline without manual tuning.
    """
    model = CatBoostClassifier(
        random_state=random_state,
        verbose=100
    )
    model.fit(x_train, y_train)
    metrics = _evaluate(model, x_test, y_test, 'CatBoost')
    return model, metrics


def train_all(x_train, x_test, y_train, y_test) -> pd.DataFrame:
    """
    Train all 3 models and return a ranked accuracy comparison DataFrame.
    """
    results = []

    print("Training Random Forest...")
    _, rf_metrics = train_random_forest(x_train, x_test, y_train, y_test)
    results.append(rf_metrics)

    print("\nTraining XGBoost...")
    _, xgb_metrics = train_xgboost(x_train, x_test, y_train, y_test)
    results.append(xgb_metrics)

    print("\nTraining CatBoost...")
    _, cat_metrics = train_catboost(x_train, x_test, y_train, y_test)
    results.append(cat_metrics)

    df = (
        pd.DataFrame(results)
        .sort_values('Accuracy', ascending=False)
        .reset_index(drop=True)
    )
    df.index += 1
    print("\n📊 Model Comparison:\n")
    print(df.to_string())
    return df
