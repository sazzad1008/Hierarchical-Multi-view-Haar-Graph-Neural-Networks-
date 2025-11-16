"""
Multi-view Graph Dataset

Dataset class for handling multi-view graph data
"""

import torch
from torch.utils.data import Dataset
from typing import List, Tuple, Optional
import numpy as np


class MultiViewGraphDataset(Dataset):
    """
    Dataset for multi-view graph learning
    
    Args:
        node_features (torch.Tensor): Node feature matrix (num_nodes, feature_dim)
        edge_indices (List[torch.Tensor]): List of edge indices for each view
        labels (torch.Tensor): Node labels for classification
        train_mask (Optional[torch.Tensor]): Boolean mask for training nodes
        val_mask (Optional[torch.Tensor]): Boolean mask for validation nodes
        test_mask (Optional[torch.Tensor]): Boolean mask for test nodes
    """
    
    def __init__(
        self,
        node_features: torch.Tensor,
        edge_indices: List[torch.Tensor],
        labels: torch.Tensor,
        train_mask: Optional[torch.Tensor] = None,
        val_mask: Optional[torch.Tensor] = None,
        test_mask: Optional[torch.Tensor] = None
    ):
        self.node_features = node_features
        self.edge_indices = edge_indices
        self.labels = labels
        self.num_views = len(edge_indices)
        self.num_nodes = node_features.shape[0]
        
        # Create default masks if not provided
        if train_mask is None:
            num_train = int(0.6 * self.num_nodes)
            num_val = int(0.2 * self.num_nodes)
            
            indices = torch.randperm(self.num_nodes)
            train_mask = torch.zeros(self.num_nodes, dtype=torch.bool)
            val_mask = torch.zeros(self.num_nodes, dtype=torch.bool)
            test_mask = torch.zeros(self.num_nodes, dtype=torch.bool)
            
            train_mask[indices[:num_train]] = True
            val_mask[indices[num_train:num_train + num_val]] = True
            test_mask[indices[num_train + num_val:]] = True
        
        self.train_mask = train_mask
        self.val_mask = val_mask
        self.test_mask = test_mask
    
    def __len__(self) -> int:
        return self.num_nodes
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, List[torch.Tensor], torch.Tensor]:
        """
        Get a single data point
        
        Returns:
            Tuple of (node_features, edge_indices, label)
        """
        return self.node_features[idx], self.edge_indices, self.labels[idx]
    
    def get_splits(self) -> Tuple[Tuple, Tuple, Tuple]:
        """
        Get train/val/test splits
        
        Returns:
            Tuple of ((train_features, train_edges, train_labels),
                     (val_features, val_edges, val_labels),
                     (test_features, test_edges, test_labels))
        """
        train_data = (
            self.node_features[self.train_mask],
            self.edge_indices,
            self.labels[self.train_mask]
        )
        
        val_data = (
            self.node_features[self.val_mask],
            self.edge_indices,
            self.labels[self.val_mask]
        )
        
        test_data = (
            self.node_features[self.test_mask],
            self.edge_indices,
            self.labels[self.test_mask]
        )
        
        return train_data, val_data, test_data
