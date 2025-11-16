"""
Simple example demonstrating the basic usage of HMV-Haar-GNN

This script creates a synthetic multi-view graph dataset and trains
the HMV-Haar-GNN model on it.
"""

import torch
import numpy as np

# Set random seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)

def create_synthetic_dataset():
    """Create a simple synthetic multi-view graph dataset"""
    print("Creating synthetic dataset...")
    
    # Parameters
    num_nodes = 100
    num_views = 3
    input_dim = 32
    num_classes = 5
    
    # Generate random node features
    node_features = torch.randn(num_nodes, input_dim)
    print(f"  Node features: {node_features.shape}")
    
    # Generate random edge indices for each view
    edge_indices = []
    for v in range(num_views):
        # Create random edges (ensuring valid node indices)
        num_edges = 200
        edge_index = torch.randint(0, num_nodes, (2, num_edges))
        edge_indices.append(edge_index)
        print(f"  View {v+1} edges: {edge_index.shape}")
    
    # Generate random labels
    labels = torch.randint(0, num_classes, (num_nodes,))
    print(f"  Labels: {labels.shape}")
    
    return node_features, edge_indices, labels, num_classes


def main():
    """Main function"""
    print("=" * 60)
    print("HMV-Haar-GNN Simple Example")
    print("=" * 60)
    
    # Import model (after checking if dependencies are installed)
    try:
        from src.models import HMVHaarGNN
        from src.data import MultiViewGraphDataset
    except ImportError as e:
        print(f"\nError importing modules: {e}")
        print("\nPlease install required dependencies:")
        print("  pip install -r requirements.txt")
        return
    
    # Create synthetic dataset
    node_features, edge_indices, labels, num_classes = create_synthetic_dataset()
    
    # Create dataset object
    dataset = MultiViewGraphDataset(
        node_features=node_features,
        edge_indices=edge_indices,
        labels=labels
    )
    print(f"\nDataset created:")
    print(f"  Number of nodes: {dataset.num_nodes}")
    print(f"  Number of views: {dataset.num_views}")
    print(f"  Train nodes: {dataset.train_mask.sum().item()}")
    print(f"  Val nodes: {dataset.val_mask.sum().item()}")
    print(f"  Test nodes: {dataset.test_mask.sum().item()}")
    
    # Initialize model
    print("\nInitializing model...")
    model = HMVHaarGNN(
        num_views=dataset.num_views,
        input_dim=node_features.shape[1],
        hidden_dims=[64, 32],
        output_dim=num_classes,
        num_levels=2,
        dropout=0.5
    )
    
    num_params = sum(p.numel() for p in model.parameters())
    print(f"  Model parameters: {num_params:,}")
    
    # Try a forward pass
    print("\nTesting forward pass...")
    model.eval()
    with torch.no_grad():
        output = model(node_features, edge_indices)
    print(f"  Output shape: {output.shape}")
    print(f"  Expected shape: ({dataset.num_nodes}, {num_classes})")
    
    if output.shape == (dataset.num_nodes, num_classes):
        print("\n✓ Forward pass successful!")
    else:
        print("\n✗ Forward pass failed - shape mismatch")
    
    print("\n" + "=" * 60)
    print("Example completed!")
    print("=" * 60)
    print("\nNext steps:")
    print("  1. Check train.py for full training example")
    print("  2. See notebooks/example_usage.md for detailed usage")
    print("  3. Read appendix/ for mathematical details")
    print("  4. Adapt the code for your own multi-view graph datasets")


if __name__ == '__main__':
    main()
