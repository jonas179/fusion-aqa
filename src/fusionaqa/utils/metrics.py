from typing import Dict

import numpy as np
from scipy.stats import pearsonr, spearmanr


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=np.float32)
    y_pred = np.asarray(y_pred, dtype=np.float32)
    if y_true.size == 0 or y_pred.size == 0:
        return {"mae": 0.0, "rmse": 0.0, "pearson": 0.0, "spearman": 0.0}
    mae = float(np.mean(np.abs(y_true - y_pred)))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    if len(y_true) > 1 and np.std(y_true) > 1e-8 and np.std(y_pred) > 1e-8:
        p_obj = pearsonr(y_true, y_pred)
        s_obj = spearmanr(y_true, y_pred)
        if hasattr(p_obj, "statistic"):
            p = float(p_obj.statistic)
        else:
            p = float(p_obj[0])
        if hasattr(s_obj, "statistic"):
            s = float(s_obj.statistic)
        elif hasattr(s_obj, "correlation"):
            s = float(s_obj.correlation)
        else:
            s = float(s_obj[0])
    else:
        p = 0.0
        s = 0.0
    return {"mae": mae, "rmse": rmse, "pearson": p, "spearman": s}


def multiclass_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=np.int64).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=np.int64).reshape(-1)
    n = int(min(y_true.size, y_pred.size))
    if n <= 0:
        return {"accuracy": 0.0, "macro_f1": 0.0}
    y_true = y_true[:n]
    y_pred = y_pred[:n]
    acc = float(np.mean(y_true == y_pred))

    classes = sorted(set(y_true.tolist()) | set(y_pred.tolist()))
    f1_list = []
    for c in classes:
        tp = float(np.sum((y_pred == c) & (y_true == c)))
        fp = float(np.sum((y_pred == c) & (y_true != c)))
        fn = float(np.sum((y_pred != c) & (y_true == c)))
        precision = tp / (tp + fp + 1e-6)
        recall = tp / (tp + fn + 1e-6)
        f1 = 2.0 * precision * recall / (precision + recall + 1e-6)
        f1_list.append(float(f1))
    macro_f1 = float(np.mean(f1_list)) if f1_list else 0.0
    return {"accuracy": acc, "macro_f1": macro_f1}


def binary_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=np.int64).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=np.int64).reshape(-1)
    n = int(min(y_true.size, y_pred.size))
    if n <= 0:
        return {"accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0}
    y_true = y_true[:n]
    y_pred = y_pred[:n]
    y_true = (y_true > 0).astype(np.int64)
    y_pred = (y_pred > 0).astype(np.int64)

    tp = float(np.sum((y_pred == 1) & (y_true == 1)))
    tn = float(np.sum((y_pred == 0) & (y_true == 0)))
    fp = float(np.sum((y_pred == 1) & (y_true == 0)))
    fn = float(np.sum((y_pred == 0) & (y_true == 1)))

    acc = (tp + tn) / max(1.0, tp + tn + fp + fn)
    precision = tp / (tp + fp + 1e-6)
    recall = tp / (tp + fn + 1e-6)
    f1 = 2.0 * precision * recall / (precision + recall + 1e-6)
    return {"accuracy": float(acc), "precision": float(precision), "recall": float(recall), "f1": float(f1)}


def multilabel_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Compute multilabel metrics on binary matrices [N, C].
    Returns:
      - subset_accuracy: exact match ratio
      - micro_precision / micro_recall / micro_f1
      - macro_f1: mean per-class F1
      - num_samples / num_classes
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    if y_true.ndim == 1:
        y_true = y_true.reshape(-1, 1)
    if y_pred.ndim == 1:
        y_pred = y_pred.reshape(-1, 1)
    if y_true.ndim != 2 or y_pred.ndim != 2:
        return {
            "subset_accuracy": 0.0,
            "micro_precision": 0.0,
            "micro_recall": 0.0,
            "micro_f1": 0.0,
            "macro_f1": 0.0,
            "num_samples": 0,
            "num_classes": 0,
        }

    n = int(min(y_true.shape[0], y_pred.shape[0]))
    c = int(min(y_true.shape[1], y_pred.shape[1])) if n > 0 else 0
    if n <= 0 or c <= 0:
        return {
            "subset_accuracy": 0.0,
            "micro_precision": 0.0,
            "micro_recall": 0.0,
            "micro_f1": 0.0,
            "macro_f1": 0.0,
            "num_samples": 0,
            "num_classes": 0,
        }

    y_true = (y_true[:n, :c] > 0).astype(np.int64)
    y_pred = (y_pred[:n, :c] > 0).astype(np.int64)

    subset_acc = float(np.mean(np.all(y_true == y_pred, axis=1)))

    tp = float(np.sum((y_pred == 1) & (y_true == 1)))
    fp = float(np.sum((y_pred == 1) & (y_true == 0)))
    fn = float(np.sum((y_pred == 0) & (y_true == 1)))
    micro_precision = tp / (tp + fp + 1e-6)
    micro_recall = tp / (tp + fn + 1e-6)
    micro_f1 = 2.0 * micro_precision * micro_recall / (micro_precision + micro_recall + 1e-6)

    per_class_f1 = []
    for j in range(c):
        t = y_true[:, j]
        p = y_pred[:, j]
        c_tp = float(np.sum((p == 1) & (t == 1)))
        c_fp = float(np.sum((p == 1) & (t == 0)))
        c_fn = float(np.sum((p == 0) & (t == 1)))
        # Ignore classes with zero support and zero prediction.
        if (c_tp + c_fp + c_fn) <= 1e-8:
            continue
        c_precision = c_tp / (c_tp + c_fp + 1e-6)
        c_recall = c_tp / (c_tp + c_fn + 1e-6)
        c_f1 = 2.0 * c_precision * c_recall / (c_precision + c_recall + 1e-6)
        per_class_f1.append(float(c_f1))
    macro_f1 = float(np.mean(per_class_f1)) if per_class_f1 else 0.0

    return {
        "subset_accuracy": subset_acc,
        "micro_precision": float(micro_precision),
        "micro_recall": float(micro_recall),
        "micro_f1": float(micro_f1),
        "macro_f1": macro_f1,
        "num_samples": int(n),
        "num_classes": int(c),
    }
