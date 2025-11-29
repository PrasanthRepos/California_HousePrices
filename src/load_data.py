# src/load_data.py
"""
Load YOUR housing CSV (the one downloaded) and copy it into the project data/ folder.
Run:
    python -m src.load_data
"""

import pandas as pd
import os
import shutil

# 👉 CHANGE THIS TO THE CORRECT PATH OF YOUR DOWNLOADED CSV
ORIGINAL_PATH = r"C:\Users\INE12455431\Downloads\housing.csv"

def load_and_save(destination="data/housing.csv"):
    if not os.path.exists(ORIGINAL_PATH):
        raise FileNotFoundError(f"Could not find source file: {ORIGINAL_PATH}")

    os.makedirs(os.path.dirname(destination), exist_ok=True)
    shutil.copy(ORIGINAL_PATH, destination)
    print(f"Copied dataset to: {destination}")

    df = pd.read_csv(destination)
    print("Columns detected:", list(df.columns))
    return df

if __name__ == "__main__":
    load_and_save()
