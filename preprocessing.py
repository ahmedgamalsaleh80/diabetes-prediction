"""
preprocessing.py
----------------
Handles all data preprocessing steps:
1. Load dataset
2. Handle missing values (zeros in medical columns → replaced with mean)
3. Z-score normalization
"""

import numpy as np
import pandas as pd


# Columns that may have biologically impossible zeros (treated as missing)
ZERO_AS_MISSING = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']

FEATURE_COLS = [
    'Pregnancies', 'Glucose', 'BloodPressure',
    'SkinThickness', 'Insulin', 'BMI',
    'DiabetesPedigreeFunction', 'Age'
]


def load_data(filepath: str):
    """Load CSV dataset and return a pandas DataFrame."""
    df = pd.read_csv(filepath)
    return df


def impute_missing(df: pd.DataFrame) -> pd.DataFrame:
    """
    Replace 0s in medical columns with the column mean.
    These zeros are medically impossible and represent missing data.
    """
    df = df.copy()
    for col in ZERO_AS_MISSING:
        if col in df.columns:
            col_mean = df[col].replace(0, np.nan).mean()
            df[col] = df[col].replace(0, col_mean)
    return df


def zscore_normalize(X: np.ndarray, mean=None, std=None):
    """
    Apply Z-score normalization: (x - mean) / std
    If mean/std are provided, use them (for inference on new samples).
    Returns: normalized X, mean, std
    """
    if mean is None:
        mean = X.mean(axis=0)
    if std is None:
        std = X.std(axis=0)
    # Avoid division by zero
    std_safe = np.where(std == 0, 1, std)
    X_norm = (X - mean) / std_safe
    return X_norm, mean, std


def train_test_split(X: np.ndarray, y: np.ndarray, test_ratio=0.2, seed=42):
    """Simple manual train/test split."""
    np.random.seed(seed)
    indices = np.random.permutation(len(X))
    test_size = int(len(X) * test_ratio)
    test_idx = indices[:test_size]
    train_idx = indices[test_size:]
    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]


def preprocess_pipeline(filepath: str):
    """
    Full preprocessing pipeline.
    Returns: X_train, X_test, y_train, y_test, mean, std
    """
    # 1. Load
    df = load_data(filepath)

    # 2. Impute
    df = impute_missing(df)

    # 3. Extract features and labels
    X = df[FEATURE_COLS].values.astype(float)
    y = df['Outcome'].values.astype(int)

    # 4. Split
    X_train, X_test, y_train, y_test = train_test_split(X, y)

    # 5. Normalize (fit on train, apply to both)
    X_train, mean, std = zscore_normalize(X_train)
    X_test, _, _ = zscore_normalize(X_test, mean=mean, std=std)

    return X_train, X_test, y_train, y_test, mean, std


def preprocess_single(sample: list, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """
    Preprocess a single patient record for inference.
    sample: list of 8 feature values in FEATURE_COLS order
    """
    x = np.array(sample, dtype=float).reshape(1, -1)
    x_norm, _, _ = zscore_normalize(x, mean=mean, std=std)
    return x_norm
