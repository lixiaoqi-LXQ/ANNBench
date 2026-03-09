"""
Metrics for evaluating ANN algorithms.
"""
import numpy as np


def compute_recall(ground_truth: np.ndarray, predictions: np.ndarray, k: int = 10) -> float:
    """
    Compute recall@k.

    Args:
        ground_truth: Ground truth neighbor indices of shape (n_queries, k)
        predictions: Predicted neighbor indices of shape (n_queries, k)
        k: Number of neighbors to consider

    Returns:
        Recall score (average fraction of true neighbors found)
    """
    # Handle cases where predictions may be -1 (not found)
    pred_valid = predictions >= 0

    matches = 0
    total = 0

    for gt, pred, valid in zip(ground_truth, predictions, pred_valid):
        # Get top-k predictions that are valid
        valid_pred = pred[valid]

        # Count matches
        matches += len(np.intersect1d(gt, valid_pred))
        total += k

    if total == 0:
        return 0.0

    return matches / total


def compute_recall_at_k(ground_truth: np.ndarray, predictions: np.ndarray,
                       k_list: list) -> dict:
    """
    Compute recall@k for multiple k values.

    Args:
        ground_truth: Ground truth neighbor indices of shape (n_queries, max_k)
        predictions: Predicted neighbor indices of shape (n_queries, max_k)
        k_list: List of k values to compute recall for

    Returns:
        Dictionary mapping k to recall score
    """
    results = {}
    max_k = min(ground_truth.shape[1], predictions.shape[1])

    for k in k_list:
        if k > max_k:
            results[k] = compute_recall(ground_truth, predictions, max_k)
        else:
            results[k] = compute_recall(ground_truth[:, :k], predictions[:, :k], k)

    return results
