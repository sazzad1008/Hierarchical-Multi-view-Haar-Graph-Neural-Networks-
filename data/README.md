# Data Directory

This directory contains the datasets used for training and evaluating HMV-Haar-GNN.

## Structure

- `raw/`: Raw, unprocessed datasets
- `processed/`: Preprocessed datasets ready for training

## Supported Dataset Formats

### Multi-view Graph Format

Each dataset should contain:

1. **Node features** (`features.npy` or `features.pt`):
   - Shape: (num_nodes, feature_dim)
   - Type: numpy array or PyTorch tensor

2. **Edge indices for each view** (`edges_view{i}.npy` or `edges_view{i}.pt`):
   - Shape: (2, num_edges) where first row is source nodes, second row is target nodes
   - Type: numpy array or PyTorch tensor
   - Multiple files for multiple views

3. **Labels** (`labels.npy` or `labels.pt`):
   - Shape: (num_nodes,)
   - Type: numpy array or PyTorch tensor

### Example Directory Structure

```
data/
├── raw/
│   └── my_dataset/
│       ├── features.npy
│       ├── edges_view1.npy
│       ├── edges_view2.npy
│       ├── edges_view3.npy
│       └── labels.npy
└── processed/
    └── my_dataset/
        └── processed_data.pt
```

## Adding Your Own Dataset

1. Place raw data files in `data/raw/your_dataset_name/`
2. Follow the format described above
3. Run preprocessing (if needed):
   ```python
   from src.data import preprocess_dataset
   preprocess_dataset('data/raw/your_dataset_name', 'data/processed/your_dataset_name')
   ```

## Standard Benchmark Datasets

Instructions for downloading standard benchmarks:

### Citation Networks (Cora, Citeseer, Pubmed)

These can be automatically downloaded using PyTorch Geometric:

```python
from torch_geometric.datasets import Planetoid

dataset = Planetoid(root='data/raw', name='Cora')
```

### Custom Multi-view Construction

For datasets without explicit multiple views, you can construct views based on:
- Different similarity metrics (cosine, Euclidean, etc.)
- Different graph construction methods (k-NN, ε-radius, etc.)
- Different feature subsets
- Domain-specific relationships

## Data Statistics

Summary statistics for common datasets will be documented here after experiments.

| Dataset | Nodes | Edges (avg) | Views | Classes | Features |
|---------|-------|-------------|-------|---------|----------|
| TBD     | -     | -           | -     | -       | -        |

## Data Preprocessing

Common preprocessing steps:
- Feature normalization
- Graph construction from raw data
- Train/validation/test split generation
- Missing value imputation

See preprocessing scripts in `src/data/` for implementation details.
