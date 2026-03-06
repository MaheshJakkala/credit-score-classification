"""
preprocessing.py
----------------
Full preprocessing pipeline for the Credit Score Classification project.

This dataset has uniquely complex data quality issues:
- Numerical columns stored as strings with corrupt placeholders
- Per-customer longitudinal structure (8 records per customer)
- Systematic error codes in numeric fields (-1, -100)
- Mixed corrupt placeholder strings in categorical fields

Usage:
    from src.preprocessing import load_and_preprocess
    X_train, X_test, y_train, y_test = load_and_preprocess("data/train.csv")
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.model_selection import train_test_split


# Columns originally stored as strings but should be numerical
WRONG_TYPE_COLS = [
    'Age', 'Annual_Income', 'Num_of_Loan', 'Num_of_Delayed_Payment',
    'Changed_Credit_Limit', 'Outstanding_Debt',
    'Amount_invested_monthly', 'Monthly_Balance'
]

# Columns to impute using KNN (remaining numerical nulls)
NULL_NUMERICAL_COLS = [
    'Monthly_Inhand_Salary', 'Num_of_Delayed_Payment', 'Changed_Credit_Limit',
    'Num_Credit_Inquiries', 'Amount_invested_monthly', 'Monthly_Balance'
]


def load_data(filepath: str) -> pd.DataFrame:
    """Load raw CSV. Use low_memory=False due to mixed-type columns."""
    df = pd.read_csv(filepath, low_memory=False)
    return df


def drop_non_informative(df: pd.DataFrame) -> pd.DataFrame:
    """
    Drop columns that carry no predictive signal:
    - ID, Name, SSN: unique per record
    - Month: time index (static classification task)
    """
    df.drop(columns=['ID', 'Name', 'SSN', 'Month'], inplace=True)
    return df


def fix_wrong_types(df: pd.DataFrame) -> pd.DataFrame:
    """
    14 columns are stored as object (string) due to corrupt entries.
    Strategy:
      1. Detect and replace corrupt placeholder strings with NaN
      2. Strip trailing underscores
      3. Cast to float64
    """
    # Special case: Changed_Credit_Limit uses '_' as the error token
    df.loc[df['Changed_Credit_Limit'] == '_', 'Changed_Credit_Limit'] = np.nan

    for col in WRONG_TYPE_COLS:
        df[col] = df[col].astype(str).str.replace('_', '', regex=False)
        df[col] = pd.to_numeric(df[col], errors='coerce')

    return df


def per_customer_impute(df: pd.DataFrame) -> pd.DataFrame:
    """
    Each of the 12,500 customers has 8 monthly records.
    Stable attributes should be imputed using the customer's own values,
    not the global population — this is more accurate and avoids
    cross-customer data leakage in imputation.
    """
    stable_cols = ['Age', 'Annual_Income', 'Num_of_Loan', 'Num_Credit_Inquiries',
                   'Outstanding_Debt', 'Total_EMI_per_month', 'Credit_Utilization_Ratio']

    for col in stable_cols:
        df[col] = df.groupby('Customer_ID')[col].transform(
            lambda x: x.fillna(x.median())
        )

    # Age and Annual_Income: use mode (more stable for discrete-like values)
    df['Age'] = df.groupby('Customer_ID')['Age'].transform(
        lambda x: x.fillna(x.mode()[0]) if not x.mode().empty else x
    )
    df['Annual_Income'] = df.groupby('Customer_ID')['Annual_Income'].transform(
        lambda x: x.fillna(x.mode()[0]) if not x.mode().empty else x
    )
    return df


def remove_systematic_errors(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove rows with values that are clearly data entry errors:
    - Num_Bank_Accounts == -1 (always -1, 21 rows)
    - Num_of_Loan == -100 (always -100, 3,876 rows)
    - Num_Bank_Accounts > 50 (unrealistic)
    - Num_Credit_Card > 50 (unrealistic)
    """
    df = df[df['Num_Bank_Accounts'] >= 0]
    df = df[df['Num_of_Loan'] >= 0]
    df = df[df['Num_Bank_Accounts'] <= 50]
    df = df[df['Num_Credit_Card'] <= 50]
    df.reset_index(drop=True, inplace=True)
    return df


def clean_categorical_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Replace corrupt placeholder strings in categorical columns with NaN
    so they can be properly imputed.
    """
    df.loc[df['Occupation'] == '_______', 'Occupation'] = np.nan
    df.loc[df['Credit_Mix'] == '_', 'Credit_Mix'] = np.nan
    df.loc[df['Payment_of_Min_Amount'] == 'NM', 'Payment_of_Min_Amount'] = np.nan
    df.loc[df['Payment_Behaviour'] == '!@9#%8', 'Payment_Behaviour'] = np.nan
    return df


def knn_impute_numerical(df: pd.DataFrame) -> pd.DataFrame:
    """
    KNN imputation for remaining numerical nulls.
    Preserves feature correlations better than mean/median imputation
    for financially correlated columns.
    """
    imputer = KNNImputer()
    df[NULL_NUMERICAL_COLS] = pd.DataFrame(
        imputer.fit_transform(df[NULL_NUMERICAL_COLS]),
        columns=NULL_NUMERICAL_COLS
    )
    return df


def mode_impute_categorical(df: pd.DataFrame, categorical_cols) -> pd.DataFrame:
    """Mode imputation for categorical nulls (most_frequent strategy)."""
    imputer = SimpleImputer(strategy='most_frequent')
    df[categorical_cols] = pd.DataFrame(
        imputer.fit_transform(df[categorical_cols]),
        columns=categorical_cols
    )
    return df


def drop_correlated_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Drop Monthly_Inhand_Salary — highly correlated with Annual_Income.
    Keeping both would double-count the same financial signal.
    """
    df.drop(columns=['Monthly_Inhand_Salary'], inplace=True, errors='ignore')
    return df


def encode_and_scale(df: pd.DataFrame):
    """
    1. Encode target: Poor→0, Good→1, Standard→2
    2. LabelEncode all categorical features
    3. StandardScale all numerical features
    Returns X, y as numpy arrays.
    """
    # Encode target
    y = df['Credit_Score'].map({'Poor': 0, 'Good': 1, 'Standard': 2})
    df.drop(columns=['Credit_Score'], inplace=True)

    # Identify column types
    numerical = df.select_dtypes(include=['float64', 'int64']).columns
    categorical = df.select_dtypes(include=['object']).columns

    # Label encode categoricals
    for col in categorical:
        df[col] = LabelEncoder().fit_transform(df[col])

    # Standard scale numericals
    df[numerical] = StandardScaler().fit_transform(df[numerical])

    return df.values, y.values


def load_and_preprocess(filepath: str, test_size: float = 0.2, random_state: int = 42):
    """
    Full end-to-end preprocessing pipeline.

    Returns:
        x_train, x_test, y_train, y_test — numpy arrays ready for model training
    """
    df = load_data(filepath)
    df = drop_non_informative(df)
    df = fix_wrong_types(df)
    df = per_customer_impute(df)
    df = remove_systematic_errors(df)
    df = clean_categorical_columns(df)
    df = knn_impute_numerical(df)

    categorical = df.select_dtypes(include=['object']).columns
    categorical = [c for c in categorical if c not in ['Credit_Score', 'Customer_ID']]
    df = mode_impute_categorical(df, categorical)

    df.drop(columns=['Customer_ID'], inplace=True, errors='ignore')
    df = drop_correlated_features(df)

    X, y = encode_and_scale(df)

    return train_test_split(X, y, test_size=test_size, random_state=random_state)
