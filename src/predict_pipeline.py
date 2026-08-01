from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from src.config import ARTIFACTS_DIR, MODELS_DIR


class IntrusionDetectionPipeline:
    """Production Inference Pipeline for the XGBoost Intrusion Detection Model."""

    def __init__(self, model_path: Path = None, encoder_path: Path = None, feature_names_path: Path = None,):
        """Loads all required trained model artifacts into memory."""
        self.model_path = model_path or (MODELS_DIR / "xgb_model.joblib")
        self.encoder_path = encoder_path or (ARTIFACTS_DIR / "label_encoder.joblib")
        self.feature_names_path = feature_names_path or (ARTIFACTS_DIR / "feature_names.joblib")

        print("Loading Production Inference Artifacts...")
        self.model = joblib.load(self.model_path)
        self.label_encoder = joblib.load(self.encoder_path)
        self.feature_names = joblib.load(self.feature_names_path)
        self.class_names = list(self.label_encoder.classes_)
        print(f"Model loaded from    : {self.model_path.name}")
        print(f"Features expected    : {len(self.feature_names)}")
        print(f"Target attack classes : {len(self.class_names)}")

    def _align_features(self, df_raw: pd.DataFrame) -> pd.DataFrame:
        """Ensures incoming data contains all expected features in the exact trained order."""
        # Reindex ensures missing columns are filled with 0 and extra columns are dropped
        X_aligned = df_raw.reindex(columns=self.feature_names, fill_value=0.0)
        return X_aligned

    def predict_batch(self, df_raw: pd.DataFrame, top_k: int = 3) -> pd.DataFrame:
        """Processes a batch of raw network flow samples and returns predictions,
        confidence scores, and top-k class rankings.
        """
        X_aligned = self._align_features(df_raw)

        # Generate numerical predictions and probability distributions
        preds_numeric = self.model.predict(X_aligned)
        preds_proba = self.model.predict_proba(X_aligned)

        # Inverse transform to string labels
        preds_labels = self.label_encoder.inverse_transform(preds_numeric)
        confidence_scores = np.max(preds_proba, axis=1)

        # Extract Top-K predictions with probabilities
        top_k_results = []
        for proba in preds_proba:
            # Sort indices by probability in descending order
            top_k_idx = np.argsort(proba)[::-1][:top_k]
            top_k_ranks = [
                f"{self.class_names[idx]} ({proba[idx] * 100:.1f}%)"
                for idx in top_k_idx
            ]
            top_k_results.append(" | ".join(top_k_ranks))

        # Build output dataframe
        results_df = df_raw.copy()
        results_df["Predicted_Attack"] = preds_labels
        results_df["Confidence_Score"] = confidence_scores
        results_df[f"Top_{top_k}_Predictions"] = top_k_results

        return results_df

    def predict_single(self, sample_dict: dict, top_k: int = 3) -> dict:
        """Processes a single network flow dictionary and returns a structured JSON-like prediction result."""
        df_single = pd.DataFrame([sample_dict])
        results_df = self.predict_batch(df_single, top_k=top_k)
        
        row = results_df.iloc[0]
        return {
            "Predicted_Attack": row["Predicted_Attack"],
            "Confidence_Score": float(row["Confidence_Score"]),
            f"Top_{top_k}_Classes": row[f"Top_{top_k}_Predictions"].split(" | "),
        }