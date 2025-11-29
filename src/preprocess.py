# src/preprocess.py
"""
Preprocessing for YOUR housing dataset.
Target column: median_house_value
"""

import pandas as pd
import os
from sklearn.model_selection import train_test_split

TARGET = "median_house_value"

def load_csv(path="data/housing.csv"):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset not found at {path}. Run: python -m src.load_data")
    return pd.read_csv(path)

def prepare_xy(df):
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    return X, y

def get_splits(path="data/housing.csv", test_size=0.2, random_state=42):
    df = load_csv(path)
    X, y = prepare_xy(df)
    return train_test_split(X, y, test_size=test_size, random_state=random_state)
