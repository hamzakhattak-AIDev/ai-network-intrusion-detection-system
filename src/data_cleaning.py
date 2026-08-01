from datetime import datetime
import numpy as np
import pandas as pd
from src.config import CONSTANT_COLS, ID_COLS, THROUGHPUT_COLS

def _log(message: str) -> None:
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"{timestamp} - INFO - {message}")


def load_and_concatenate(file_paths: list[str]) -> pd.DataFrame:
    dfs = []
    for path in file_paths:
        df_temp = pd.read_csv(path)
        df_temp.columns = df_temp.columns.str.strip()
        dfs.append(df_temp)

    df_raw = pd.concat(dfs, ignore_index=True)
    _log(f"Concatenated {len(file_paths)} raw files -> Shape: {df_raw.shape}")
    return df_raw


def clean_dataset(df: pd.DataFrame, retain_duplicates: bool = True) -> pd.DataFrame:
    df_clean = df.copy()

    #Standardize Target Label Column
    label_col = [c for c in df_clean.columns if "label" in c.lower()][0]
    df_clean["Label"] = (df_clean[label_col].astype(str).str.strip().str.upper())
    if label_col != "Label":
        df_clean.drop(columns=[label_col], inplace=True)

    #Drop Identifier Metadata (Preserving schema integrity for remainder)
    df_clean.drop(columns=[c for c in ID_COLS if c in df_clean.columns], inplace=True)
    _log(f"Metadata IDs removed -> Shape: {df_clean.shape[0]:,} rows x {df_clean.shape[1]} cols")

    #Explicit Duplicate Policy
    dups_count = df_clean.duplicated().sum()
    if not retain_duplicates:
        df_clean.drop_duplicates(inplace=True)
        _log(f"Dropped {dups_count:,} duplicate rows -> Shape: {df_clean.shape[0]:,} rows")
    else:
        _log(f"Retained {dups_count:,} duplicate flows (Automated attacks/scans naturally emit identical sequential flow logs).")

    #Remove The 8 Zero-Variance Constant Features
    cols_to_drop = [c for c in CONSTANT_COLS if c in df_clean.columns]
    df_clean.drop(columns=cols_to_drop, inplace=True)
    _log(f"Dropped {len(cols_to_drop)} constant columns -> Shape: {df_clean.shape[0]:,} rows x {df_clean.shape[1]} cols")

    #EDA-Compliant Inf & Missing Value Handling
    num_cols = df_clean.select_dtypes(include=[np.number]).columns

    for col in num_cols:
        df_clean[col] = df_clean[col].replace([np.inf, -np.inf], np.nan)

        if col in THROUGHPUT_COLS:
            # EDA Finding: Inf caused by Duration = 0. Clip at 99.9th percentile.
            max_valid = df_clean[col].dropna().quantile(0.999)
            df_clean[col] = df_clean[col].fillna(max_valid)
        else:
            # Standard feature missingness -> Median Imputation
            df_clean[col] = df_clean[col].fillna(df_clean[col].median())

    _log("EDA Inf/NaN handling complete.")
    return df_clean