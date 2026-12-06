"""Section 5: Model evaluation metrics (MAE, RMSE) and risk alert evaluation."""

from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd


@dataclass
class CountingEvalResult:
    """Standard crowd-counting evaluation metrics."""
    mae: float
    rmse: float
    mape: float
    num_samples: int
    dataframe: pd.DataFrame


def evaluate_counting(predictions: List[float], ground_truths: List[float], sample_names: List[str] = None) -> CountingEvalResult:
    """Compute MAE, RMSE, and MAPE between predicted and ground-truth counts."""
    pred = np.asarray(predictions, dtype=np.float64)
    gt = np.asarray(ground_truths, dtype=np.float64)
    if pred.shape != gt.shape or pred.size == 0:
        raise ValueError("Predictions and ground truths must be non-empty arrays of the same length.")

    abs_err = np.abs(pred - gt)
    sq_err = (pred - gt) ** 2
    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean(sq_err)))
    mape = float(np.mean(abs_err / np.maximum(gt, 1.0)) * 100.0)

    names = sample_names if sample_names else [f"Sample_{i+1:03d}" for i in range(len(pred))]
    df = pd.DataFrame({
        "Sample": names,
        "Ground Truth": np.round(gt, 1),
        "Predicted": np.round(pred, 1),
        "Absolute Error": np.round(abs_err, 2),
    })
    return CountingEvalResult(mae=mae, rmse=rmse, mape=mape, num_samples=len(pred), dataframe=df)


def evaluate_risk_classification(y_true: List[str], y_pred: List[str]) -> Tuple[Dict[str, float], pd.DataFrame]:
    """Compute Precision, Recall, F1-score (macro) and Confusion Matrix for risk labels."""
    labels = ["Low", "Medium", "High"]
    matrix = np.zeros((3, 3), dtype=int)
    idx_map = {lbl: i for i, lbl in enumerate(labels)}

    for t, p in zip(y_true, y_pred):
        if t in idx_map and p in idx_map:
            matrix[idx_map[t], idx_map[p]] += 1

    precisions, recalls, f1s = [], [], []
    for i in range(3):
        tp = matrix[i, i]
        fp = int(np.sum(matrix[:, i]) - tp)
        fn = int(np.sum(matrix[i, :]) - tp)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        precisions.append(prec)
        recalls.append(rec)
        f1s.append(f1)

    accuracy = float(np.trace(matrix) / max(1, np.sum(matrix)))
    metrics = {
        "Accuracy": accuracy,
        "Macro Precision": float(np.mean(precisions)),
        "Macro Recall": float(np.mean(recalls)),
        "Macro F1-Score": float(np.mean(f1s)),
    }
    cm_df = pd.DataFrame(matrix, index=[f"True {l}" for l in labels], columns=[f"Pred {l}" for l in labels])
    return metrics, cm_df


def generate_benchmark_samples(dataset_name: str = "ShanghaiTech Part B", n: int = 30) -> CountingEvalResult:
    """Generate realistic illustrative benchmark samples for the Evaluation dashboard."""
    rng = np.random.default_rng(2026 if "B" in dataset_name else (101 if "A" in dataset_name else 303))
    if "Part A" in dataset_name:
        gt = rng.integers(180, 950, size=n).astype(float)
        noise = rng.normal(0, 48, size=n)
    elif "UCF-QNRF" in dataset_name:
        gt = rng.integers(250, 1400, size=n).astype(float)
        noise = rng.normal(0, 72, size=n)
    else:  # ShanghaiTech Part B
        gt = rng.integers(35, 290, size=n).astype(float)
        noise = rng.normal(0, 11, size=n)

    pred = np.maximum(1.0, gt + noise)
    names = [f"{dataset_name.split()[0]}_IMG_{i+1:03d}" for i in range(n)]
    return evaluate_counting(pred.tolist(), gt.tolist(), names)
