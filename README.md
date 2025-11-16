# Hierarchical Multi-view Haar Graph Neural Networks

This repository contains the implementation of Hierarchical Multi-view Haar Graph Neural Networks (HMH-GNN), a novel approach for graph-based learning tasks including graph classification and node classification.

## Repository Link

To cite this repository in your paper, use the following GitHub link:

```
https://github.com/sazzad1008/Hierarchical-Multi-view-Haar-Graph-Neural-Networks-
```

## Citation

If you use this code in your research, please cite:

```bibtex
@software{hmh_gnn,
  author = {Sazzad, Abdullah},
  title = {Hierarchical Multi-view Haar Graph Neural Networks},
  year = {2025},
  url = {https://github.com/sazzad1008/Hierarchical-Multi-view-Haar-Graph-Neural-Networks-},
  note = {GitHub repository}
}
```

## Usage

```bash
python -m hmh.train --dataset Mutag --epochs 200 --runs 5 --lambda_div 0.1 --lambda_rec 0.1
```

## Project Structure

- `models.py` - Neural network models including heterogeneous graph attention layers
- `train.py` - Training scripts
- `eval.py` - Evaluation utilities
- `coarsen.py` - Graph coarsening operations
- `utils.py` - Utility functions
- `losses.py` - Loss functions
- `a graph classification.ipynb` - Graph classification experiments
- `b_ Node Classification.ipynb` - Node classification experiments
- `APPENDIX.pdf` - Supplementary materials
