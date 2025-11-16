# Mathematical Derivations

## 1. Haar Wavelet Transform on Graphs

### 1.1 Definition

The Haar wavelet transform for graph signals is defined as a hierarchical decomposition that separates graph signals into approximation and detail components at multiple scales.

For a graph signal $\mathbf{x} \in \mathbb{R}^n$ on a graph $G = (V, E)$:

**Approximation coefficients:**
$$\mathbf{a}^{(l)} = \frac{1}{\sqrt{2}}(\mathbf{x}_i + \mathbf{x}_j)$$

**Detail coefficients:**
$$\mathbf{d}^{(l)} = \frac{1}{\sqrt{2}}(\mathbf{x}_i - \mathbf{x}_j)$$

where $(i, j)$ represents connected nodes at level $l$.

### 1.2 Multi-resolution Analysis

The hierarchical decomposition at level $L$ can be expressed as:

$$\mathbf{x} = \mathbf{a}^{(L)} + \sum_{l=1}^{L} \mathbf{d}^{(l)}$$

### 1.3 Reconstruction Formula

The inverse Haar transform reconstructs the original signal:

$$\mathbf{x}_i = \frac{1}{\sqrt{2}}(\mathbf{a}^{(l)} + \mathbf{d}^{(l)})$$
$$\mathbf{x}_j = \frac{1}{\sqrt{2}}(\mathbf{a}^{(l)} - \mathbf{d}^{(l)})$$

## 2. Multi-view Graph Learning

### 2.1 View-specific Representations

For each view $v \in \{1, \ldots, V\}$, we learn a representation:

$$\mathbf{H}^{(v)} = f^{(v)}(\mathbf{X}, \mathbf{A}^{(v)})$$

where $\mathbf{A}^{(v)}$ is the adjacency matrix for view $v$.

### 2.2 Attention-based Fusion

The fusion of multiple views uses learned attention weights:

$$\alpha_v = \frac{\exp(\mathbf{w}_v^T \mathbf{h}_v)}{\sum_{k=1}^{V} \exp(\mathbf{w}_k^T \mathbf{h}_k)}$$

$$\mathbf{H} = \sum_{v=1}^{V} \alpha_v \mathbf{H}^{(v)}$$

## 3. Theoretical Analysis

### 3.1 Expressiveness

**Theorem 1:** The hierarchical Haar decomposition increases the expressive power of GNNs by capturing multi-scale graph structures.

*Proof sketch:* The Haar transform provides a basis that can represent both local and global graph patterns through its multi-resolution analysis...

### 3.2 Computational Complexity

**Proposition 1:** The time complexity of the forward pass is $O(L \cdot |E| \cdot d)$, where $L$ is the number of hierarchical levels, $|E|$ is the number of edges, and $d$ is the feature dimension.

### 3.3 Convergence Guarantees

**Theorem 2:** Under standard assumptions (Lipschitz continuity, bounded gradients), the training procedure converges to a stationary point.

## 4. Additional Properties

### 4.1 Orthogonality

The Haar basis functions are orthogonal:
$$\langle \phi_i, \phi_j \rangle = \delta_{ij}$$

### 4.2 Energy Preservation

The total energy is preserved under the Haar transform:
$$\|\mathbf{x}\|^2 = \|\mathbf{a}^{(L)}\|^2 + \sum_{l=1}^{L} \|\mathbf{d}^{(l)}\|^2$$

## References

1. Haar, A. (1910). "Zur Theorie der orthogonalen Funktionensysteme"
2. Coifman, R. R., & Maggioni, M. (2006). "Diffusion wavelets"
3. Hammond, D. K., Vandergheynst, P., & Gribonval, R. (2011). "Wavelets on graphs via spectral graph theory"
