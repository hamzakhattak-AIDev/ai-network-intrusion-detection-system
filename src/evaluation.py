"""Evaluation Engine for Security Models.
Unified, zero-duplication framework for evaluating classifiers, tracking
metrics without precision loss, capturing prediction metadata, and generating
audits.
"""

from datetime import datetime
from pathlib import Path
import time
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


class ModelEvaluator:
  """Centralized evaluation engine to train, benchmark, and audit ML models."""

  def __init__(self, target_names: list = None):
    self.target_names = target_names
    self.results_history = []

  def evaluate_model(
      self,
      model,
      X_train: pd.DataFrame,
      y_train: pd.Series,
      X_eval: pd.DataFrame,
      y_eval: pd.Series,
      model_name: str,
      fit_model: bool = True,
  ) -> dict:
    """Evaluates a model, captures predictions and probabilities, benchmarks timing, and logs metrics."""
    train_time = 0.0

    # Fit Model & Benchmark Training Time
    if fit_model:
      start_train = time.perf_counter()
      model.fit(X_train, y_train)
      train_time = time.perf_counter() - start_train

    # Benchmark Inference Latency
    start_inf = time.perf_counter()
    y_pred = model.predict(X_eval)
    inf_time_total = time.perf_counter() - start_inf
    latency_per_sample_ms = (inf_time_total / len(X_eval)) * 1000.0

    # Capture Probabilities / Decision Function
    y_prob = None
    if hasattr(model, "predict_proba"):
      try:
        y_prob = model.predict_proba(X_eval)
      except Exception:
        y_prob = None
    elif hasattr(model, "decision_function"):
      try:
        y_prob = model.decision_function(X_eval)
      except Exception:
        y_prob = None

    # Calculate Core Metrics
    accuracy = accuracy_score(y_eval, y_pred)
    balanced_acc = balanced_accuracy_score(y_eval, y_pred)
    precision_macro = precision_score(
        y_eval, y_pred, average="macro", zero_division=0
    )
    recall_macro = recall_score(
        y_eval, y_pred, average="macro", zero_division=0
    )
    f1_macro = f1_score(y_eval, y_pred, average="macro", zero_division=0)
    f1_weighted = f1_score(y_eval, y_pred, average="weighted", zero_division=0)

    # Build Metrics Dictionary
    metrics_data = {
        "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Model": model_name,
        "Estimator": type(model).__name__,
        "Train Samples": len(X_train),
        "Eval Samples": len(X_eval),
        "Accuracy": accuracy,
        "Balanced Acc": balanced_acc,
        "Precision (Macro)": precision_macro,
        "Recall (Macro)": recall_macro,
        "F1 (Macro)": f1_macro,
        "F1 (Weighted)": f1_weighted,
        "Train Time (s)": train_time,
        "Latency (ms/sample)": latency_per_sample_ms,
    }

    # Append to Registry
    self.results_history.append(metrics_data)

    # Classification Report & Confusion Matrix
    clf_report = classification_report(
        y_eval,
        y_pred,
        target_names=self.target_names,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_eval, y_pred)

    return {
        "metrics": metrics_data,
        "predictions": y_pred,
        "probabilities": y_prob,
        "true_labels": y_eval,
        "confusion_matrix": cm,
        "classification_report": clf_report,
        "model": model,
    }

  def get_comparison_table(self) -> pd.DataFrame:
    """Returns a consolidated comparison DataFrame sorted by Macro F1-score."""
    df = pd.DataFrame(self.results_history)
    if not df.empty and "F1 (Macro)" in df.columns:
      df = df.sort_values("F1 (Macro)", ascending=False).reset_index(drop=True)
    return df

  def print_model_audit(self, eval_results: dict):
    """Prints a clean, standardized executive model audit."""
    m = eval_results["metrics"]
    num_classes = len(self.target_names) if self.target_names else "N/A"

    print("                      MODEL AUDIT                     ")
    print(f"Model               : {m['Model']} ({m['Estimator']})")
    print(f"Train Samples       : {m['Train Samples']:,}")
    print(f"Eval Samples        : {m['Eval Samples']:,}")
    print(f"Classes             : {num_classes}")
    print(f"Accuracy            : {m['Accuracy'] * 100:.2f}%")
    print(f"Balanced Accuracy   : {m['Balanced Acc'] * 100:.2f}%")
    print(f"Macro Recall        : {m['Recall (Macro)'] * 100:.2f}%")
    print(f"Macro Precision     : {m['Precision (Macro)'] * 100:.2f}%")
    print(f"Macro F1            : {m['F1 (Macro)'] * 100:.2f}%")
    print(f"Weighted F1         : {m['F1 (Weighted)'] * 100:.2f}%")
    print(f"Training Time       : {m['Train Time (s)']:.4f} sec")
    print(f"Inference Latency   : {m['Latency (ms/sample)']:.6f} ms/sample")

  def print_per_class_report(self, eval_results: dict):
    """Displays per-class metrics breakdown for inspecting minority attack detection."""
    report = eval_results["classification_report"]
    df_report = pd.DataFrame(report).transpose()
    print("\n--- Per-Class Classification Breakdown ---")
    print(df_report.to_string())

  def plot_confusion_matrix(
      self,
      eval_results: dict,
      normalize: bool = True,
      figsize: tuple = (10, 8),
      save_path: Path = None,
  ):
    """Plots and optionally saves a normalized confusion matrix heatmap with safe directory creation."""
    cm = eval_results["confusion_matrix"]
    if normalize:
      row_sum = cm.sum(axis=1, keepdims=True)
      cm = np.divide(
          cm,
          row_sum,
          out=np.zeros_like(cm, dtype=float),
          where=row_sum != 0,
      )

    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(
        cm,
        annot=False,
        fmt=".2f" if normalize else "d",
        cmap="Blues",
        xticklabels=self.target_names,
        yticklabels=self.target_names,
        ax=ax,
    )
    ax.set_title(f"Confusion Matrix: {eval_results['metrics']['Model']}")
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("True Class")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()

    if save_path:
      save_path = Path(save_path)
      save_path.parent.mkdir(parents=True, exist_ok=True)
      fig.savefig(save_path, dpi=300)
      print(f"Confusion matrix saved to {save_path}")

    plt.show()
    plt.close(fig)