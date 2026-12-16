import numpy as np


def compute_nrmse(pred: np.ndarray, true: np.ndarray, eps: float = 1e-10, mask: np.ndarray = None) -> float:
    """
    Compute normalized Root Mean Squared Error (nRMSE).

    Normalizes RMSE by the standard deviation of the true signal,
    making the metric comparable across different signal magnitudes.

    Args:
        pred: Predicted values array, or None (returns sentinel).
        true: Ground truth values array.
        eps: Small constant to avoid division by zero.

    Returns:
        nRMSE value in [0, ∞). Returns 1e6 if pred is None.
    """
    if pred is None:
        return 1e6
    # Convert inputs to numpy arrays if they aren't already
    pred = np.asarray(pred, dtype=float)
    true = np.asarray(true, dtype=float)
    # Empty input (e.g. train_fraction=1.0 → empty test set): no metric to
    # compute; return NaN cleanly instead of emitting numpy RuntimeWarnings.
    if true.size == 0 or pred.size == 0:
        return float('nan')
    # Check for NaN/Inf in pred (defensive, rollout_candidate should return None if NaN)
    if not np.all(np.isfinite(pred)):
        return 1e6
    if mask is not None:
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != true.shape:
            return 1e6
        if not np.any(mask):
            return 1e6
        diff = pred - true
        diff = diff[mask]
        # Check for NaN/Inf in diff (shouldn't happen if pred and true are finite)
        if not np.all(np.isfinite(diff)):
            return 1e6
        rmse = np.sqrt(np.mean(diff ** 2))
        std = np.std(true[mask])
    else:
        diff = pred - true
        # Check for NaN/Inf in diff (shouldn't happen if pred and true are finite)
        if not np.all(np.isfinite(diff)):
            return 1e6
        rmse = np.sqrt(np.mean(diff ** 2))
        std = np.std(true)
    # Check for NaN/Inf in rmse or std
    if not np.isfinite(rmse) or not np.isfinite(std):
        return 1e6
    result = rmse / (std + eps)
    if not np.isfinite(result):
        return 1e6
    return result


