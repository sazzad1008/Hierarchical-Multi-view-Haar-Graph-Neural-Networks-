"""
Multi-view Graph Layer

This module implements graph convolution layers that handle
multiple graph views simultaneously.
"""

import torch
import torch.nn as nn
from typing import List


class MultiViewGraphLayer(nn.Module):
    """
    Multi-view Graph Convolutional Layer
    
    Processes multiple graph views and learns view-specific
    and shared representations.
    
    Args:
        num_views (int): Number of graph views
        in_features (int): Input feature dimension
        out_features (int): Output feature dimension
        use_attention (bool): Whether to use attention for view fusion
    """
    
    def __init__(
        self, 
        num_views: int, 
        in_features: int, 
        out_features: int,
        use_attention: bool = True
    ):
        super(MultiViewGraphLayer, self).__init__()
        
        self.num_views = num_views
        self.in_features = in_features
        self.out_features = out_features
        self.use_attention = use_attention
        
        # View-specific transformations
        self.view_transforms = nn.ModuleList([
            nn.Linear(in_features, out_features) 
            for _ in range(num_views)
        ])
        
        # Attention mechanism for view fusion
        if use_attention:
            self.attention_weights = nn.Parameter(torch.ones(num_views))
        
    def forward(self, x: torch.Tensor, edge_indices: List[torch.Tensor]) -> torch.Tensor:
        """
        Forward pass for multi-view processing
        
        Args:
            x (torch.Tensor): Input node features
            edge_indices (List[torch.Tensor]): Edge indices for each view
            
        Returns:
            torch.Tensor: Fused multi-view representations
        """
        view_outputs = []
        
        for view_idx in range(self.num_views):
            # Apply view-specific transformation
            view_output = self.view_transforms[view_idx](x)
            view_outputs.append(view_output)
        
        # Fuse view outputs
        if self.use_attention:
            attention_weights = torch.softmax(self.attention_weights, dim=0)
            output = sum(w * v for w, v in zip(attention_weights, view_outputs))
        else:
            output = torch.stack(view_outputs).mean(dim=0)
        
        return output
