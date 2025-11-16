"""
Training script for Hierarchical Multi-view Haar Graph Neural Networks
"""

import torch
import torch.nn as nn
import torch.optim as optim
from typing import Dict, List, Optional
import yaml
import argparse
from pathlib import Path

from src.models import HMVHaarGNN
from src.data import MultiViewGraphDataset
from src.utils import compute_accuracy, compute_f1_score, plot_loss_curve


class Trainer:
    """
    Trainer class for HMV-Haar-GNN
    
    Args:
        model: The HMV-Haar-GNN model
        dataset: Multi-view graph dataset
        config: Configuration dictionary
    """
    
    def __init__(
        self,
        model: HMVHaarGNN,
        dataset: MultiViewGraphDataset,
        config: Dict
    ):
        self.model = model
        self.dataset = dataset
        self.config = config
        
        # Setup device
        self.device = torch.device(
            'cuda' if torch.cuda.is_available() and config.get('use_cuda', True) else 'cpu'
        )
        self.model.to(self.device)
        
        # Setup optimizer
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=config.get('learning_rate', 0.01),
            weight_decay=config.get('weight_decay', 5e-4)
        )
        
        # Setup loss function
        self.criterion = nn.CrossEntropyLoss()
        
        # Training history
        self.train_losses = []
        self.val_losses = []
        self.val_accuracies = []
        
    def train_epoch(self) -> float:
        """
        Train for one epoch
        
        Returns:
            Average training loss
        """
        self.model.train()
        self.optimizer.zero_grad()
        
        # Forward pass
        output = self.model(
            self.dataset.node_features.to(self.device),
            [edge_idx.to(self.device) for edge_idx in self.dataset.edge_indices]
        )
        
        # Compute loss only on training nodes
        loss = self.criterion(
            output[self.dataset.train_mask],
            self.dataset.labels[self.dataset.train_mask].to(self.device)
        )
        
        # Backward pass
        loss.backward()
        self.optimizer.step()
        
        return loss.item()
    
    def evaluate(self, mask: torch.Tensor) -> tuple:
        """
        Evaluate model on given mask
        
        Args:
            mask: Boolean mask for evaluation nodes
            
        Returns:
            Tuple of (loss, accuracy)
        """
        self.model.eval()
        
        with torch.no_grad():
            output = self.model(
                self.dataset.node_features.to(self.device),
                [edge_idx.to(self.device) for edge_idx in self.dataset.edge_indices]
            )
            
            loss = self.criterion(
                output[mask],
                self.dataset.labels[mask].to(self.device)
            )
            
            accuracy = compute_accuracy(
                output[mask].cpu(),
                self.dataset.labels[mask]
            )
        
        return loss.item(), accuracy
    
    def train(self, num_epochs: int):
        """
        Train the model for multiple epochs
        
        Args:
            num_epochs: Number of training epochs
        """
        print(f"Training on {self.device}")
        print(f"Number of parameters: {sum(p.numel() for p in self.model.parameters())}")
        
        for epoch in range(num_epochs):
            # Train
            train_loss = self.train_epoch()
            self.train_losses.append(train_loss)
            
            # Validate
            val_loss, val_acc = self.evaluate(self.dataset.val_mask)
            self.val_losses.append(val_loss)
            self.val_accuracies.append(val_acc)
            
            # Print progress
            if (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch + 1}/{num_epochs}")
                print(f"  Train Loss: {train_loss:.4f}")
                print(f"  Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
        
        # Final test evaluation
        test_loss, test_acc = self.evaluate(self.dataset.test_mask)
        print(f"\nTest Loss: {test_loss:.4f}, Test Acc: {test_acc:.4f}")
        
        return self.train_losses, self.val_losses, self.val_accuracies


def main():
    """Main training function"""
    parser = argparse.ArgumentParser(description='Train HMV-Haar-GNN')
    parser.add_argument('--config', type=str, default='experiments/configs/default.yaml',
                        help='Path to config file')
    parser.add_argument('--epochs', type=int, default=200,
                        help='Number of training epochs')
    
    args = parser.parse_args()
    
    # Load config
    if Path(args.config).exists():
        with open(args.config, 'r') as f:
            config = yaml.safe_load(f)
    else:
        config = {
            'learning_rate': 0.01,
            'weight_decay': 5e-4,
            'use_cuda': True,
        }
    
    print("Configuration:")
    for key, value in config.items():
        print(f"  {key}: {value}")
    
    # Note: This is a placeholder. Actual dataset loading should be implemented
    print("\nNote: Dataset loading needs to be implemented for your specific data")
    

if __name__ == '__main__':
    main()
