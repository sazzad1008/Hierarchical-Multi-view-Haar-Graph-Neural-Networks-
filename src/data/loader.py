"""
Data loader utilities for multi-view graph datasets
"""

from torch.utils.data import DataLoader
from typing import Tuple
from .dataset import MultiViewGraphDataset


def create_data_loaders(
    dataset: MultiViewGraphDataset,
    batch_size: int = 32,
    num_workers: int = 0
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create data loaders for train/val/test splits
    
    Args:
        dataset: MultiViewGraphDataset instance
        batch_size: Batch size for data loaders
        num_workers: Number of workers for data loading
        
    Returns:
        Tuple of (train_loader, val_loader, test_loader)
    """
    # Note: For graph data, we typically use the full graph approach
    # rather than mini-batching, so this is a simplified version
    
    # For now, return None as graph datasets are typically processed as a whole
    # This can be extended for mini-batch graph learning
    return None, None, None
