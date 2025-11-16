# Supplementary Tables

This directory contains supplementary tables for the paper.

## Table List

### Dataset Information

- `dataset_statistics.csv`: Statistics of all datasets used
- `dataset_characteristics.csv`: Characteristics of multi-view graphs

### Experimental Results

- `main_results.csv`: Complete experimental results on all datasets
- `ablation_study.csv`: Detailed ablation study results
- `hyperparameter_sensitivity.csv`: Hyperparameter sensitivity analysis
- `computational_cost.csv`: Computational resource requirements

### Comparison Tables

- `baseline_comparison.csv`: Comparison with baseline methods
- `sota_comparison.csv`: Comparison with state-of-the-art methods

## Table Guidelines

All tables should be:
- In CSV format for easy processing
- Properly formatted with clear headers
- Include units where applicable
- Contain standard deviations or confidence intervals for experimental results

## Placeholder

*Note: Tables will be populated as experiments are conducted*

To add a table:
1. Generate the table from your experimental results
2. Save it in CSV format in this directory
3. Update this README with the table description
4. Reference the table in the appendix document

## Example Table Format

```csv
Dataset,Method,Accuracy,F1-Score,Time(s)
Cora,HMV-Haar-GNN,0.XX ± 0.XX,0.XX ± 0.XX,X.X
Cora,Baseline,0.XX ± 0.XX,0.XX ± 0.XX,X.X
```
