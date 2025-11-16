# Example Usage of HMV-Haar-GNN

This notebook demonstrates how to use the Hierarchical Multi-view Haar Graph Neural Networks framework.

## Setup

```python
import torch
import numpy as np
from src.models import HMVHaarGNN
from src.data import MultiViewGraphDataset
from src.utils import compute_accuracy, plot_loss_curve, visualize_embeddings
```

## 1. Create Synthetic Multi-view Graph Data

```python
# Parameters
num_nodes = 100
num_views = 3
input_dim = 32
num_classes = 5

# Generate random node features
node_features = torch.randn(num_nodes, input_dim)

# Generate random edge indices for each view
edge_indices = []
for v in range(num_views):
    # Create random edges (simplified example)
    num_edges = 200
    edge_index = torch.randint(0, num_nodes, (2, num_edges))
    edge_indices.append(edge_index)

# Generate random labels
labels = torch.randint(0, num_classes, (num_nodes,))

# Create dataset
dataset = MultiViewGraphDataset(
    node_features=node_features,
    edge_indices=edge_indices,
    labels=labels
)

print(f"Dataset created with {num_nodes} nodes and {num_views} views")
```

## 2. Initialize Model

```python
model = HMVHaarGNN(
    num_views=num_views,
    input_dim=input_dim,
    hidden_dims=[64, 32],
    output_dim=num_classes,
    num_levels=2,
    dropout=0.5
)

print(f"Model parameters: {sum(p.numel() for p in model.parameters())}")
```

## 3. Training

```python
# Training configuration
config = {
    'learning_rate': 0.01,
    'weight_decay': 5e-4,
    'use_cuda': torch.cuda.is_available()
}

# Create trainer
from train import Trainer

trainer = Trainer(model, dataset, config)

# Train
num_epochs = 100
train_losses, val_losses, val_accs = trainer.train(num_epochs)

# Plot training curves
plot_loss_curve(train_losses, val_losses, save_path='training_curve.png')
```

## 4. Evaluation

```python
# Evaluate on test set
test_loss, test_acc = trainer.evaluate(dataset.test_mask)
print(f"Test Accuracy: {test_acc:.4f}")

# Get embeddings
model.eval()
with torch.no_grad():
    embeddings = model(dataset.node_features, dataset.edge_indices)

# Visualize embeddings
visualize_embeddings(
    embeddings.cpu().numpy(),
    labels=dataset.labels.cpu().numpy(),
    method='tsne',
    save_path='embeddings_tsne.png'
)
```

## 5. Using Pretrained Model

```python
# Save model
torch.save(model.state_dict(), 'checkpoints/hmv_haar_gnn.pth')

# Load model
loaded_model = HMVHaarGNN(
    num_views=num_views,
    input_dim=input_dim,
    hidden_dims=[64, 32],
    output_dim=num_classes,
    num_levels=2,
    dropout=0.5
)
loaded_model.load_state_dict(torch.load('checkpoints/hmv_haar_gnn.pth'))
loaded_model.eval()
```

## 6. Custom Dataset

```python
# Example: Load your own multi-view graph data
# Assume you have:
# - features.npy: node features
# - edges_view1.npy, edges_view2.npy, ...: edge lists for each view
# - labels.npy: node labels

features = np.load('data/raw/features.npy')
edges_v1 = np.load('data/raw/edges_view1.npy')
edges_v2 = np.load('data/raw/edges_view2.npy')
labels = np.load('data/raw/labels.npy')

# Convert to PyTorch tensors
node_features = torch.FloatTensor(features)
edge_indices = [
    torch.LongTensor(edges_v1.T),
    torch.LongTensor(edges_v2.T)
]
labels = torch.LongTensor(labels)

# Create dataset
custom_dataset = MultiViewGraphDataset(
    node_features=node_features,
    edge_indices=edge_indices,
    labels=labels
)
```

## Next Steps

- Experiment with different hyperparameters
- Try different datasets
- Analyze learned representations
- Compare with baseline methods

See the paper and appendix for more details on the methodology and experimental setup.
