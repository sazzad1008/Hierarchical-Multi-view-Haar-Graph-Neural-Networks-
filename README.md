# Hierarchical Multi-view Haar Graph Neural Networks (HMV-Haar-GNN)

Official implementation of "Hierarchical Multi-view Haar Graph Neural Networks" - a novel framework for multi-view graph learning using hierarchical Haar wavelet transforms.

## Overview

This repository contains the code and appendix materials for our paper on Hierarchical Multi-view Haar Graph Neural Networks. The method combines:

- **Multi-view Graph Learning**: Leverages multiple graph views for improved representation learning
- **Haar Wavelet Transform**: Applies hierarchical Haar wavelets for multi-scale graph analysis
- **Deep Learning**: Integrates with Graph Neural Networks (GNNs) for end-to-end learning

## Key Features

- 🌊 Hierarchical Haar wavelet decomposition for graphs
- 👁️ Multi-view graph fusion with learned attention
- 🚀 Efficient implementation using PyTorch and PyTorch Geometric
- 📊 Comprehensive evaluation on multiple benchmark datasets
- 📚 Detailed appendix with mathematical derivations and additional experiments

## Repository Structure

```
.
├── src/                          # Source code
│   ├── models/                   # Model implementations
│   │   └── hmv_haar_gnn.py      # Main HMV-Haar-GNN model
│   ├── layers/                   # Custom layers
│   │   ├── haar_layer.py        # Haar wavelet layer
│   │   └── multi_view_layer.py  # Multi-view graph layer
│   ├── data/                     # Data processing utilities
│   │   ├── dataset.py           # Dataset class
│   │   └── loader.py            # Data loaders
│   └── utils/                    # Utility functions
│       ├── metrics.py           # Evaluation metrics
│       └── visualization.py     # Visualization tools
├── appendix/                     # Supplementary materials
│   ├── mathematical_derivations.md
│   ├── additional_experiments.md
│   ├── figures/                 # Supplementary figures
│   └── tables/                  # Supplementary tables
├── experiments/                  # Experiment configurations
│   └── configs/                 # Configuration files
├── notebooks/                    # Jupyter notebooks for analysis
├── data/                        # Data directory
│   ├── raw/                     # Raw datasets
│   └── processed/               # Processed datasets
├── train.py                     # Training script
├── requirements.txt             # Python dependencies
├── setup.py                     # Package setup
└── README.md                    # This file
```

## Installation

### Prerequisites

- Python >= 3.7
- PyTorch >= 1.10.0
- CUDA (optional, for GPU support)

### Setup

1. Clone the repository:
```bash
git clone https://github.com/sazzad1008/Hierarchical-Multi-view-Haar-Graph-Neural-Networks-.git
cd Hierarchical-Multi-view-Haar-Graph-Neural-Networks-
```

2. Create a virtual environment (recommended):
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Install the package in development mode:
```bash
pip install -e .
```

## Quick Start

### Training

Train the model with default configuration:

```bash
python train.py --config experiments/configs/default.yaml --epochs 200
```

### Using the Model

```python
import torch
from src.models import HMVHaarGNN
from src.data import MultiViewGraphDataset

# Initialize model
model = HMVHaarGNN(
    num_views=3,
    input_dim=128,
    hidden_dims=[256, 128, 64],
    output_dim=10,
    num_levels=3,
    dropout=0.5
)

# Prepare your data
# node_features: (num_nodes, input_dim)
# edge_indices: List of edge indices for each view
# labels: Node labels

# Forward pass
output = model(node_features, edge_indices)
```

## Datasets

The code supports various multi-view graph datasets:

- Citation networks (Cora, Citeseer, Pubmed)
- Social networks
- Biological networks
- Custom multi-view graphs

See `src/data/README.md` for more details on data format and preparation.

## Configuration

Model and training parameters can be configured via YAML files in `experiments/configs/`. Key parameters:

```yaml
model:
  num_views: 3              # Number of graph views
  input_dim: 128            # Input feature dimension
  hidden_dims: [256, 128]   # Hidden layer dimensions
  output_dim: 10            # Number of classes
  num_levels: 3             # Hierarchical levels for Haar transform
  dropout: 0.5              # Dropout rate

training:
  learning_rate: 0.01       # Learning rate
  weight_decay: 0.0005      # L2 regularization
  num_epochs: 200           # Training epochs
```

## Appendix Materials

Supplementary materials are available in the `appendix/` directory:

- **Mathematical Derivations**: Detailed proofs and theoretical analysis
- **Additional Experiments**: Extended experimental results and ablation studies
- **Figures**: Architecture diagrams and visualizations
- **Tables**: Complete experimental results and dataset statistics

See [appendix/README.md](appendix/README.md) for more details.

## Results

Performance on benchmark datasets:

| Dataset | Accuracy | F1-Score |
|---------|----------|----------|
| Cora    | TBD      | TBD      |
| Citeseer| TBD      | TBD      |
| Pubmed  | TBD      | TBD      |

*Note: Results will be updated after conducting experiments*

## Citation

If you use this code or find our work helpful, please cite our paper:

```bibtex
@article{hmv_haar_gnn_2024,
  title={Hierarchical Multi-view Haar Graph Neural Networks},
  author={},
  journal={},
  year={2024}
}
```

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Contact

For questions or issues, please open an issue on GitHub or contact [maintainer email].

## Acknowledgments

- PyTorch and PyTorch Geometric teams for excellent deep learning frameworks
- Research community for inspiration and baseline implementations