"""
Evaluation metrics for graph learning tasks
"""

import torch
import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from typing import Union


def compute_accuracy(
    predictions: Union[torch.Tensor, np.ndarray],
    labels: Union[torch.Tensor, np.ndarray]
) -> float:
    """
    Compute classification accuracy
    
    Args:
        predictions: Predicted labels or logits
        labels: Ground truth labels
        
    Returns:
        float: Accuracy score
    """
    if isinstance(predictions, torch.Tensor):
        predictions = predictions.cpu().numpy()
    if isinstance(labels, torch.Tensor):
        labels = labels.cpu().numpy()
    
    # If predictions are logits, get argmax
    if len(predictions.shape) > 1 and predictions.shape[1] > 1:
        predictions = np.argmax(predictions, axis=1)
    
    return accuracy_score(labels, predictions)


def compute_f1_score(
    predictions: Union[torch.Tensor, np.ndarray],
    labels: Union[torch.Tensor, np.ndarray],
    average: str = 'macro'
) -> float:
    """
    Compute F1 score
    
    Args:
        predictions: Predicted labels or logits
        labels: Ground truth labels
        average: Averaging method ('macro', 'micro', 'weighted')
        
    Returns:
        float: F1 score
    """
    if isinstance(predictions, torch.Tensor):
        predictions = predictions.cpu().numpy()
    if isinstance(labels, torch.Tensor):
        labels = labels.cpu().numpy()
    
    # If predictions are logits, get argmax
    if len(predictions.shape) > 1 and predictions.shape[1] > 1:
        predictions = np.argmax(predictions, axis=1)
    
    return f1_score(labels, predictions, average=average)
