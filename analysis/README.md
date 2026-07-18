# Analysis — Mathematical Reference

Inputs are residual-stream hidden states captured per layer; see the project [README](../README.md) for the capture pipeline.

## Notation

| Symbol | Meaning |
|--------|---------|
| $L$ | Number of layers (indices $0, \ldots, L-1$) |
| $T$ | Number of tokens in the sequence (indices $0, \ldots, T-1$) |
| $d$ | Hidden dimension |
| $\mathbf{h}_\ell(t) \in \mathbb{R}^d$ | Activation vector for token $t$ at layer $\ell$ |
| $\|\mathbf{x}\|$ | Euclidean (L2) norm |
| $\langle \mathbf{x}, \mathbf{y} \rangle$ | Dot product |

**Tensor layout.** Captured data has shape `(L, T, d)`. Row $\ell$ is the matrix $H_\ell \in \mathbb{R}^{T \times d}$ whose $t$-th row is $\mathbf{h}_\ell(t)^\top$.

**Layer transitions.** Most first-order metrics are indexed by transition $\ell \to \ell+1$ for $\ell = 0, \ldots, L-2$. Second-order metrics (curvature, velocity direction) use three consecutive layers and are indexed by $\ell = 0, \ldots, L-3$ (corresponding to transitions at layers 1 through $L-2$ in 1-based counting).

---

## Preprocessing

### Mean centering (`center_activations`)

For each layer $\ell$, subtract the mean activation across tokens:

$$
\tilde{\mathbf{h}}_\ell(t) = \mathbf{h}_\ell(t) - \frac{1}{T}\sum_{t'=0}^{T-1} \mathbf{h}_\ell(t')
$$

Equivalently, $\tilde{H}_\ell = H_\ell - \mathbf{1}\boldsymbol{\mu}_\ell^\top$ where $\boldsymbol{\mu}_\ell = \frac{1}{T}\sum_t \mathbf{h}_\ell(t)$.

Centering removes the shared “global direction” of the token cloud at a layer so that subsequent distances reflect *relative* movement among tokens, not translation of the whole cloud.

**Which metrics use centering**

| Metric | Input |
|--------|-------|
| `translation_change` | Centered activations |
| `relative_displacement`, `curvature`, `velocity_direction_consistency` | Raw (uncentered) activations |
| Rotation / Procrustes | Centered per layer pair inside `rotation.py` |

---

## Displacement analysis (`displacement.py`)

Treat consecutive layers as discrete time steps in activation space. Define the **velocity** at transition $\ell \to \ell+1$:

$$
\mathbf{v}_\ell(t) = \mathbf{h}_{\ell+1}(t) - \mathbf{h}_\ell(t)
$$

All displacement functions return one scalar per token per applicable layer transition.

### Absolute displacement — `get_translation_change`

Uses centered activations $\tilde{\mathbf{h}}$:

$$
\Delta_\ell(t) = \left\|\tilde{\mathbf{h}}_{\ell+1}(t) - \tilde{\mathbf{h}}_\ell(t)\right\|
$$

Each layer is centered independently, so $\Delta_\ell(t) \neq \|\mathbf{v}_\ell(t)\|$ in general (they match only when the layer centroids coincide).

**Range:** $\ell = 0, \ldots, L-2$; output shape conceptually `(L-1, T)`.

### Relative displacement — `get_relative_displacement`

Normalizes step size by the norm at the source layer (raw activations):

$$
\rho_\ell(t) = \frac{\left\|\mathbf{v}_\ell(t)\right\|}{\left\|\mathbf{h}_\ell(t)\right\| + \varepsilon}
$$

with $\varepsilon = 10^{-8}$. This controls for norm growth common in Pre-LN architectures: a large absolute step may be small relative to the growing residual norm.

**Range:** $\ell = 0, \ldots, L-2$.

### Discrete curvature — `get_curvature`

Define **acceleration** as the change in velocity:

$$
\mathbf{a}_\ell(t) = \mathbf{v}_{\ell+1}(t) - \mathbf{v}_\ell(t) = \mathbf{h}_{\ell+2}(t) - 2\mathbf{h}_{\ell+1}(t) + \mathbf{h}_\ell(t)
$$

Curvature (discrete analogue of $\kappa = \|\mathbf{a}\| / \|\mathbf{v}\|^2$):

$$
\kappa_\ell(t) = \frac{\left\|\mathbf{a}_\ell(t)\right\|}{\left\|\mathbf{v}_\ell(t)\right\|^2 + \varepsilon}
$$

with $\varepsilon = 10^{-16}$ on the denominator.

**Range:** $\ell = 0, \ldots, L-3$ (needs layers $\ell, \ell+1, \ell+2$).

High $\kappa$: the direction or magnitude of motion changes sharply between consecutive transitions. Low $\kappa$: approximately straight motion through activation space.

### Velocity direction consistency — `get_velocity_direction_consistency`

Cosine similarity between consecutive velocity vectors:

$$
\gamma_\ell(t) = \frac{\langle \mathbf{v}_\ell(t), \mathbf{v}_{\ell+1}(t) \rangle}{\left\|\mathbf{v}_\ell(t)\right\| \left\|\mathbf{v}_{\ell+1}(t)\right\| + \varepsilon}
$$

**Range:** $\ell = 0, \ldots, L-3$ (same as curvature).

| Value of $\gamma_\ell(t)$ | Interpretation |
|---------------------------|----------------|
| $\approx 1$ | Successive steps point in the same direction (smooth flow) |
| $\approx 0$ | Orthogonal turns |
| $< 0$ | Direction reversal |

### Pipeline — `analyze_interlayer_displacement`

For each prompt activation file:

1. Load $H \in \mathbb{R}^{L \times T \times d}$.
2. Compute the four metric tensors above.
3. Aggregate across prompts (see [Aggregation](#aggregation-aggregationpy)).
4. Serialize per-prompt tensors and aggregated plot data to JSON-friendly lists.

---

## Rotation analysis (`rotation.py`)

Rotation analysis decomposes each layer transition into an **optimal orthogonal alignment** plus a **residual** that rotation alone cannot explain. This is the *orthogonal Procrustes* problem (Kabsch algorithm), applied to the token clouds at adjacent layers.

### Point clouds

For transition $\ell \to \ell+1$, stack tokens as rows:

$$
A = H_\ell \in \mathbb{R}^{T \times d}, \quad B = H_{\ell+1} \in \mathbb{R}^{T \times d}
$$

Center each cloud (subtract column mean across tokens):

$$
A_c = A - \mathbf{1}\bar{\mathbf{a}}^\top, \quad B_c = B - \mathbf{1}\bar{\mathbf{b}}^\top
$$

where $\bar{\mathbf{a}}, \bar{\mathbf{b}} \in \mathbb{R}^d$ are column means.

### Optimal rotation — `compute_procrustes_rotation`

Find $R \in O(d)$ (orthogonal, $\det(R) = +1$) minimizing Frobenius error after rotation (translation already removed by centering):

$$
R^* = \arg\min_{R \in SO(d)} \|A_c R^\top - B_c\|_F^2
$$

**Solution.** Form the cross-covariance matrix $H = A_c^\top B_c \in \mathbb{R}^{d \times d}$. Let $H = U \Sigma V^\top$ be an SVD. Then:

$$
R^* = V S U^\top
$$

where $S = \mathrm{diag}(1, \ldots, 1, \operatorname{sign}(\det(V U^\top)))$ enforces $\det(R^*) = +1$ (proper rotation, no reflection).

On Apple MPS (no SVD), the code uses a Newton–Schulz iteration on the orthogonal polar factor of $H^\top$ (`_orthogonal_polar_factor`).

**Edge case:** If $T = 1$, rotation is undefined; the code returns $R = I_d$ and falls back to direct Euclidean distance $\|\mathbf{h}_{\ell+1} - \mathbf{h}_\ell\|$.

### Aligned residual

After optimal rotation, aligned source points are $\hat{A}_c = A_c {R^*}^\top$. Per-token squared residual:

$$
e(t) = \left\|\hat{\mathbf{a}}_c(t) - \mathbf{b}_c(t)\right\|^2
$$

### Procrustes distance — `kabsch_umeyama_distance` / `_analyze_layer_transition`

Root-mean-square residual (RMSD) after alignment:

$$
d_{\mathrm{Proc}} = \sqrt{\frac{1}{T}\sum_{t=0}^{T-1} e(t)}
$$

When `per_point=True`, returns $\sqrt{e(t)}$ per token instead of the mean.

This measures **non-rotational** mismatch: scaling, shearing, or token-specific displacement that a single global rotation cannot account for.

### Rotation magnitude — `rotation_magnitude`

Frobenius distance of $R^*$ from identity:

$$
\|R^* - I_d\|_F = \sqrt{\sum_{i,j} (R^*_{ij} - \delta_{ij})^2}
$$

Large values indicate a strong global reorientation of the centered token cloud between layers. This is a summary scalar for the whole transition (not per token).

### Axis rotation angles — `axis_rotation_angles`

For each coordinate index $j = 0, \ldots, d-1$:

$$
\theta_j = \arccos\big(\mathrm{clamp}(R^*_{jj}, -1, 1)\big)
$$

**Caveat:** For a general rotation matrix, $R_{jj}$ is not the true rotation angle about axis $j$; it is a coordinate-wise diagnostic (how much the $j$-th basis direction couples back to itself). Useful for heatmaps over hidden dimensions, but not equivalent to Euler angles.

### Per-token residual angle — `_analyze_layer_transition` (`bucket_rotation`)

After alignment, measure the angle between each aligned source vector and its target (centered) vector:

$$
\phi(t) = \arccos\left( \frac{\langle \hat{\mathbf{a}}_c(t), \mathbf{b}_c(t) \rangle}{\|\hat{\mathbf{a}}_c(t)\| \|\mathbf{b}_c(t)\| + \varepsilon} \right)
$$

Unlike $\|R - I\|_F$, this is **per token**: it captures local angular mismatch remaining after the global Procrustes rotation.

### Token-position buckets

Both rotation and displacement pipelines split tokens into `num_buckets` (default 5) contiguous segments along the sequence. Bucket boundaries:

$$
\mathrm{edge}_b = \left\lfloor \frac{b \cdot T}{B} \right\rfloor, \quad b = 0, \ldots, B
$$

For each bucket $b$, metrics are averaged over tokens $t \in [\mathrm{edge}_b, \mathrm{edge}_{b+1})$. This reveals whether early-context tokens behave differently from late-context tokens at each layer transition.

### Pipeline — `analyze_interlayer_rotation`

For each prompt and each transition $\ell = 0, \ldots, L-2$:

1. Compute $d_{\mathrm{Proc}}$, $\|R - I\|_F$, $\{\theta_j\}$, and bucket means.
2. Store per-prompt lists indexed by layer transition.
3. Aggregate across prompts for violin plots and heatmaps.

---

## Aggregation (`aggregation.py`)

Aggregation rolls per-prompt statistics into structures used by `plotting/`. No new geometry is introduced; these are reducers over the prompt dimension.

### `per_layer_distribution_summary` / `per_layer_scalar_summary`

For metric $M_\ell(t)$ and layer transition index $\ell$, concatenate all token values across prompts:

$$
\mathcal{M}_\ell = \bigoplus_{\text{prompt } p} \big\{ M_\ell^{(p)}(t) : t = 0,\ldots,T_p-1 \big\}
$$

Result: `{layer_index: numpy_array}` suitable for violin / distribution plots.

### `create_context_shift_plot_data`

For displacement magnitude $\Delta_\ell(t)$ (from `translation_change`), partition tokens into $B$ buckets and record the per-prompt bucket mean:

$$
\bar{\Delta}_{\ell,b}^{(p)} = \frac{1}{|\mathcal{T}_b|} \sum_{t \in \mathcal{T}_b} \Delta_\ell^{(p)}(t)
$$

Output array shape `(B, num_prompts)` per layer after stacking prompts.

### `aggregate_scalar_per_layer`

For prompt-level scalars $s_\ell^{(p)}$ (e.g. Procrustes distance per transition):

$$
\mathrm{data}[\ell] = \big[ s_\ell^{(1)}, s_\ell^{(2)}, \ldots \big]
$$

### `aggregate_bucket_per_layer`

Collect bucket vectors $\mathbf{s}_{\ell}^{(p)} \in \mathbb{R}^B$ across prompts into a `(B, num_prompts)` matrix per layer.

### `aggregate_axis_rotation_per_layer`

Element-wise mean of axis angles across prompts:

$$
\bar{\theta}_{\ell,j} = \frac{1}{P}\sum_{p=1}^{P} \theta_{\ell,j}^{(p)}
$$

---

## Quick reference

| Function | Formula | Layer index range |
|----------|---------|-------------------|
| `get_translation_change` | norm of centered layer step | $0 \ldots L-2$ |
| `get_relative_displacement` | velocity norm / source norm | $0 \ldots L-2$ |
| `get_curvature` | acceleration norm / velocity norm squared | $0 \ldots L-3$ |
| `get_velocity_direction_consistency` | cosine of consecutive velocities | $0 \ldots L-3$ |
| Procrustes distance | RMS of aligned residual | $0 \ldots L-2$ |
| `rotation_magnitude` | Frobenius norm of $R - I$ (scalar per transition) | $0 \ldots L-2$ |
| `axis_rotation_angles` | arccos of diagonal entries of $R$ | $0 \ldots L-2$ |
| `bucket_rotation` | mean per-token residual angle within bucket | $0 \ldots L-2$ |

See sections above for full formulas.

---

## Related code

- **Entry points:** `run_analysis.py` dispatches the metric wrappers under
  `metrics/`. The publication-facing depth-structure validation is
  implemented in `metrics/statistical_tests.py`; see `STATISTICAL_VALIDATION.md`.
- **Plots:** `plotting/displacement_plots.py`, `plotting/rotation_plots.py`, `plotting/heatmaps.py` consume the aggregated keys documented above.
