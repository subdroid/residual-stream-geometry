# residual-stream-geometry
 
**How do token representations move through an LLM's layers? This repo captures per-layer residual-stream activations while models translate and write code, then measures that motion as *displacement* (how far tokens move) and *rotation* (how the token cloud reorients) between consecutive layers.**
 
The central finding being tested:
 
> **Displacement is strongly modulated by layer depth, while rotation magnitude stays approximately constant across layers.**
 
<!-- Add the headline figure here -->
<!-- ![Depth structure](results/plots/stats/depth_structure/depth_structure_validation.png) -->
 
📄 Paper: _link when available_
 
---
 
## Setup
 
| | |
|---|---|
| **Models** | `google/gemma-2-2b-it`, `Qwen/Qwen3-0.6B`, `Qwen3-1.7B`, `Qwen3-4B`, `Qwen3-8B`, `stabilityai/stablelm-2-1_6b-chat` |
| **Tasks** | Translation (Europarl v7: en ↔ fr, cs, de, sv) and coding (LiveCodeBench) |
| **Phases** | Prefill and generation, analyzed separately |
| **Captured** | Hidden states at every layer and generation step, with optional attention and FFN sub-component activations |
| **Task quality** | BLEU and chrF for translation, pass@1 by difficulty for coding (so the geometry can be related to whether the model actually succeeded) |
 
## Metrics
 
For activations $\mathbf{h}_\ell(t)$ at layer $\ell$, token $t$:
 
| Family | Metric | What it measures |
|---|---|---|
| Displacement | **Relative displacement** $\lVert \mathbf{h}_{\ell+1} - \mathbf{h}_\ell \rVert / \lVert \mathbf{h}_\ell \rVert$ | How far tokens move, relative to their size |
| | Curvature, velocity direction | Second-order: whether the path through depth bends |
| Rotation | **Rotation magnitude** $\lVert R^* - I \rVert_F$ (orthogonal Procrustes) | How much the centered token cloud rotates between layers |
| | Procrustes residual | Token-specific deformation left after the best global rotation |
| | Angle concentration, principal angles | Whether rotation is spread out or concentrated in a few planes |
| | Singular-value spectrum | Shape of the token cloud per layer |
 
Full definitions, preprocessing (mean-centering) and tensor conventions are in [`analysis/README.md`](analysis/README.md).
 
## Statistical validation
 
The claims are tested, not just plotted. See [`STATISTICAL_VALIDATION.md`](STATISTICAL_VALIDATION.md).
 
- **Layer modulation:** coefficient of variation of the mean layer profile, compared against a permutation null that shuffles layer labels *within each prompt*.
- **Practical constancy of rotation:** a pre-declared equivalence test (< 3% relative variation across layers).
- **Dominant peak depth** and **middle-layer slowdown**, with 95% intervals.
- **Hierarchical bootstrap:** conditions are resampled first, then prompts within conditions, so every translation direction and coding difficulty counts equally.
- **Holm correction** across the 12 model × phase tests for each observable.
- Unit tests for the validation code are in [`tests/`](tests/).
 
## Reproduce
 
```bash
pip install torch transformers scipy numpy matplotlib tqdm sacrebleu datasets   # TODO: add requirements.txt
 
# 1. Data
bash data/download_data.sh          # Europarl v7 pairs
python scripts/preprocess.py
 
# 2. Capture activations (resumable: completed model/task pairs are skipped)
python run_capture.py               # --force to recompute
 
# 3. Task quality
python run_eval.py
 
# 4. Metrics, statistics and plots
python run_analysis.py --displacement --all --rotation --all
python run_analysis.py --plot
```
 
The statistics tables come out as CSV and LaTeX in `results/stats/depth_structure/`, and the figures in `results/plots/`.
 
## Layout
 
```
capture/     forward hooks, async .npz writer, model loading
metrics/     one module per metric + statistical_tests.py
analysis/    displacement / rotation math, aggregation
eval/        BLEU/chrF and pass@1 scoring
plotting/    heatmaps, per-metric plots
tests/       statistical validation tests
```
 
## Scope
 
These tests establish layer structure and practical constancy. They do not establish causal mechanisms or a joint displacement–rotation decomposition.
 
---
Sunit Bhattacharya, ProRata AI · contributions from @mm73-nu
 
