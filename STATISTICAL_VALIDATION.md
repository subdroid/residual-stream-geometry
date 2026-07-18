# Statistical validation

The paper treats displacement and rotation as independent geometric
descriptions. The validation directly tests its central depth-structure claim:

> Displacement is strongly modulated by layer, while rotation magnitude is
> approximately constant across layers.

Existing metric JSON files are reused. Activations and metrics are not
recomputed.

## Displacement: layer modulation

For each prompt, relative displacement is averaged over tokens within each
layer transition. Conditions are weighted equally.

Layer modulation is:

```text
SD of the mean layer profile / mean of the mean layer profile
```

A permutation null independently shuffles layer labels within every prompt,
preserving each prompt's marginal displacement values while destroying common
depth structure. The test reports the observed modulation, a 95% hierarchical
bootstrap interval, and a one-sided permutation p-value.

## Rotation: practical constancy

Rotation magnitude already contains one scalar per prompt and layer. Relative
layer variation is:

```text
(maximum layer value - minimum layer value) / mean layer value
```

An approximately constant profile is predeclared as less than 3% variation.
The analysis reports the observed variation, its bootstrap interval, and a
one-sided equivalence tail probability. Equivalence requires both an
adjusted p-value below 0.05 and a one-sided 95% upper bound below 3%.

## Rotation structure beyond magnitude

Constant magnitude does not imply identical rotations. Two additional saved
observables are therefore tested for layer modulation using the same
prompt-level permutation procedure as displacement:

- **Angle concentration** measures whether rotational change is broadly
  distributed or concentrated in fewer rotational planes. It is an efficient
  proxy derived from `R-I`, not a full eigendecomposition.
- **Procrustes residual** measures the token-specific mismatch remaining after
  global orthogonal alignment. It is a deformation diagnostic, not rotation
  magnitude.

Mean angle is omitted because it is nearly redundant with rotation magnitude.
Cross-covariance spectral norms are retained as exploratory outputs because
they are sensitive to activation scale and sequence length.

## Dominant layer peaks

The dominant transition is the global maximum of the equal-condition mean
profile. It is reported for relative displacement, Procrustes residual, and
angle concentration; rotation magnitude is excluded because its profile meets
the practical-constancy criterion.

Conditions and prompts are hierarchically resampled to produce a 95% interval
over normalized peak depth. Results also include the probability that the peak
falls in the early, middle, or late third of the model and the probability that
it remains within one transition of the observed peak.

## Middle-layer slowdown

Relative displacement is also tested for a targeted middle-layer reduction.
Each model is divided into normalized depth thirds, and slowdown is:

```text
(mean of early and late thirds - middle-third mean) / overall mean
```

Positive values indicate lower displacement in the middle. Coding and
translation are tested separately in prefill and generation. Inference uses
the same hierarchical bootstrap and within-prompt layer-permutation null, with
Holm correction across all model-task-phase comparisons.

## Sampling and multiplicity

- The prompt is the replication unit.
- Conditions are resampled first, then prompts within conditions.
- Translation directions and coding difficulties therefore contribute equally.
- Prefill and generation are analyzed separately.
- Models are the fixed benchmark set tested here.
- Holm correction is applied separately within each observable's 12
  model-by-phase tests.

These tests establish layer structure and practical constancy, not causal
validity or a joint displacement-rotation decomposition.

## Commands

```bash
# Existing metric results are reused; completed metrics are skipped.
python run_analysis.py --displacement
python run_analysis.py --rotation --rotation-magnitude

# Regenerate metric plots and the depth-structure validation figure.
python run_analysis.py --plot
```

Outputs:

- `results/stats/depth_structure/validation.json`
- `results/stats/depth_structure/depth_structure_table.csv`
- `results/stats/depth_structure/depth_structure_table.tex`
- `results/stats/depth_structure/benchmark_summary_table.tex`
- `results/stats/depth_structure/dominant_peak_table.csv`
- `results/stats/depth_structure/peak_summary_table.tex`
- `results/stats/depth_structure/dominant_peak_by_model_table.tex`
- `results/stats/depth_structure/middle_slowdown_table.csv`
- `results/stats/depth_structure/middle_slowdown_summary.tex`
- `results/plots/stats/depth_structure/depth_structure_validation.png`
- `results/plots/stats/depth_structure/rotation_structure_validation.png`
- `results/plots/stats/depth_structure/dominant_peak_layers.png`
- `results/plots/stats/depth_structure/middle_layer_slowdown.png`
