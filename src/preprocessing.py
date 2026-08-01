from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from src.config import ARTIFACTS_DIR, PROCESSED_DATA_DIR, RANDOM_STATE, TARGET_COL, TEST_SIZE, VAL_SIZE

class MLDataPipeline:
    def __init__(self):
        self.label_encoder = LabelEncoder()
        self.scaler = StandardScaler()


    def validate_input_data(self, df: pd.DataFrame, target_col: str):
        """sanity check for critical data flaws before split."""
        assert target_col in df.columns, f"Target column '{target_col}' not found in DataFrame!"
        assert df.isna().sum().sum() == 0, "DataFrame contains missing (NaN) values!"
        assert not np.isinf(df.drop(columns=[target_col]).values).any(), "DataFrame contains infinite values!"
        print("Zero NaNs, zero Infinites, target column verified.")


    def prepare_splits(self, df: pd.DataFrame, target_col: str = TARGET_COL, test_size: float = TEST_SIZE, val_size: float = VAL_SIZE) -> dict:
        """Validates, encodes target labels, and performs leak-free stratified splits."""
        self.validate_input_data(df, target_col)

        X = df.drop(columns = [target_col])
        y = df[target_col]

        y_encoded = pd.Series(
            self.label_encoder.fit_transform(y), index=y.index, name=target_col,
        )

        # Stratified Split 1: Train+Val vs Test
        X_train_val, X_test, y_train_val, y_test = train_test_split(X, y_encoded, test_size=test_size, stratify=y_encoded, random_state=RANDOM_STATE)

        # Stratified Split 2: Train vs Val
        relative_val_size = val_size / (1.0 - test_size)
        X_train, X_val, y_train, y_val = train_test_split(X_train_val, y_train_val, test_size=relative_val_size, stratify=y_train_val, random_state=RANDOM_STATE)
        print(
            f"Train: {X_train.shape[0]:,} | Val: {X_val.shape[0]:,} | Test: {X_test.shape[0]:,}"
        )
        return {
            "train": {"X": X_train, "y": y_train},
            "val": {"X": X_val, "y": y_val},
            "test": {"X": X_test, "y": y_test},
        }


    def build_tree_track(self, splits: dict) -> dict:
        """Returns clean, unscaled feature copies for Tree-based models (XGBoost, RF, LightGBM)."""
        return {
            "X_train": splits["train"]["X"].copy(),
            "X_val": splits["val"]["X"].copy(),
            "X_test": splits["test"]["X"].copy(),
            "y_train": splits["train"]["y"].copy(),
            "y_val": splits["val"]["y"].copy(),
            "y_test": splits["test"]["y"].copy(),
        }


    def build_linear_track(self, splits: dict, log_columns: list) -> dict:
        """Log-transforms skewed features and applies StandardScaler while maintaining pandas indices."""
        X_tr = splits["train"]["X"].copy()
        X_v = splits["val"]["X"].copy()
        X_te = splits["test"]["X"].copy()

        valid_log_col = [col for col in log_columns if col in X_tr.columns]
        for col in valid_log_col:
            X_tr[col] = np.log1p(np.maximum(0, X_tr[col]))
            X_v[col] = np.log1p(np.maximum(0, X_v[col]))
            X_te[col] = np.log1p(np.maximum(0, X_te[col]))
        

        X_tr_scaled = pd.DataFrame(
            self.scaler.fit_transform(X_tr),
            columns = X_tr.columns,
            index = X_tr.index
        )
        X_v_scaled = pd.DataFrame(
            self.scaler.transform(X_v),
            columns = X_v.columns,
            index = X_v.index
        )
        X_te_scaled = pd.DataFrame(
            self.scaler.transform(X_te),
            columns = X_te.columns,
            index = X_te.index,
        )

        return {
            "X_train": X_tr_scaled,
            "X_val": X_v_scaled,
            "X_test": X_te_scaled,
            "y_train": splits["train"]["y"].copy(),
            "y_val": splits["val"]["y"].copy(),
            "y_test": splits["test"]["y"].copy(),
        }


    def save_artifacts(self, feature_names: list):
        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

        joblib.dump(self.label_encoder, ARTIFACTS_DIR / "label_encoder.joblib")
        joblib.dump(self.scaler, ARTIFACTS_DIR / "standard_scaler.joblib")
        joblib.dump(feature_names, ARTIFACTS_DIR / "feature_names.joblib")

        mapping_df = pd.DataFrame(
            {
                "Encoded_Label" : range(len(self.label_encoder.classes_)),
                "Attack_Class" : self.label_encoder.classes_,
            }
        )
        mapping_df.to_csv(ARTIFACTS_DIR / "label_mapping.csv", index = False)
        print(f"[ARTIFACTS SAVED] Scaler, Encoders, Feature Names & Mapping -> {ARTIFACTS_DIR}")


    def save_split_datasets(self, tree_track: dict, linear_track: dict):
        PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

        # Save Tree Track
        tree_track["X_train"].to_parquet(PROCESSED_DATA_DIR / "X_train_tree.parquet")
        tree_track["X_val"].to_parquet(PROCESSED_DATA_DIR / "X_val_tree.parquet")
        tree_track["X_test"].to_parquet(PROCESSED_DATA_DIR / "X_test_tree.parquet")

        # Save Linear Track
        linear_track["X_train"].to_parquet(PROCESSED_DATA_DIR / "X_train_linear.parquet")
        linear_track["X_val"].to_parquet(PROCESSED_DATA_DIR / "X_val_linear.parquet")
        linear_track["X_test"].to_parquet(PROCESSED_DATA_DIR / "X_test_linear.parquet")

        # Save Target Series
        tree_track["y_train"].to_frame().to_parquet(PROCESSED_DATA_DIR / "y_train.parquet")
        tree_track["y_val"].to_frame().to_parquet(PROCESSED_DATA_DIR / "y_val.parquet")
        tree_track["y_test"].to_frame().to_parquet(PROCESSED_DATA_DIR / "y_test.parquet")

        print(f"[SPLITS SAVED] All dataset tracks persisted to Parquet -> {PROCESSED_DATA_DIR}")


