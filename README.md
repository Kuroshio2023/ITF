# FiCS: Faithful Set-Level Attribution via Counterfactual Signals

Reference implementation of **FiCS**, a set-level feature attribution method based on the
counterfactual change in the model's predicted-class probability when a set of pixels is
replaced by an in-filling distribution. FiCS extends the pointwise information-gain map to
sets: it measures the log-ratio between `p_f(y | x)` and the expected probability after a
set `S` is in-filled. The repository also includes **Sparse_FiCS**, the set-uniform variant
of FiCS.

Evaluated on **ImageNet** and **Caltech-UCSD Birds (CUB)** across VGG16, ResNet101,
DenseNet121, and MobileNetV3, against the H-Sets paper's reported results.

---

## Naming note (important)

The codebase, filenames, CLI flags, JSON tags, and some comments still use **ITF**
("Information Theoretic Attribution") and **Sparse_ITF** for anonymity and historical
reasons. In this README:

- **FiCS** = the method called **ITF** in the code.
- **Sparse_FiCS** = the method called **Sparse_ITF** in the code.
- `run_itf.py` = the dense/two-level FiCS runner.
- `run_sparse_itf.py` = the FiCS + Sparse_FiCS runner; `--set_uniform` enables Sparse_FiCS.
- JSON files may be tagged `itf_...` or `..._setuniform.json`.

These legacy names are intentional. Do not rename the JSON tags or aggregation keys unless
you also update `aggregate_itf_5runs.py`.

## Cache/log note

The previous `cache/` result JSONs and `logs/` from the ITF runs have been deleted. This
repository does **not** ship precomputed FiCS/Sparse_FiCS result caches or run logs.
`cache/` and `logs/` are generated directories. You must run the pipeline (or restore your
own caches) before aggregating results.

---

## Table of Contents

- [Method](#method)
- [Theory and appendix-backed guarantees](#theory-and-appendix-backed-guarantees)
- [Metrics](#metrics)
- [Results](#results)
- [Appendix table index](#appendix-table-index)
- [Hyperparameters](#hyperparameters)
- [Repository Structure](#repository-structure)
- [Setup](#setup)
- [Downloading Datasets](#downloading-datasets)
- [Downloading SAM and Model Checkpoints](#downloading-sam-and-model-checkpoints)
- [Running the Pipeline](#running-the-pipeline)
- [Ablations](#ablations)
- [Troubleshooting](#troubleshooting)
- [Citation](#citation)

---

## Method

For an input image `x ∈ ℝᵈ`, classifier `f`, and predicted class
`y = argmax_c f_c(x)`, FiCS attributes a pixel set `S ⊆ [d]` by

```
φ_q(S) = log p_f(y | x)  −  log E_{X_S ~ q(·|x_{−S})}[ p_f(y | X_S, x_{−S}) ]     (1)
```

where `q(·|x_{−S})` is the in-filling distribution for the removed pixels.

- `φ_q(S) > 0`: the set `S` supports the prediction.
- `φ_q(S) < 0`: the set `S` argues against the prediction.
- `φ_q(S) = 0`: `y` is conditionally independent of `S` under the fill.

**Zero fill.** The default is `q = δ(x_S = 0)`, which makes the expectation deterministic:
one forward pass per set, no Monte Carlo. This also aligns FiCS with the counterfactual used
by removal-based faithfulness metrics such as ROAD.

**Two-stage attribution.**

1. **Set proposals.** SAM's automatic mask generator (ViT-H) proposes semantic regions with
   area ∈ [50, 5000], stability > 0.9, NMS-IoU 0.7.
2. **Set + pixel scoring.** Compute `φ_q(S)` at each SAM proposal (top-`B=5` refined at fine
   granularity) and at coarse 32×32 or 64×64 blocks everywhere.

**Two-level hierarchy.** Coarse blocks (32×32 for CUB, 64×64 for ImageNet) give global
structure; the top-`B=5` SAM proposals are refined at 8×8 blocks inside the mask. This trades
roughly 8× compute for image-boundary fidelity and was validated to have no metric impact
(see `cache/itf_ablations/` after running ablations).

### Sparse_FiCS (set-uniform)

`--set_uniform` on `run_sparse_itf.py` produces the sparse variant used in the results table.
The flag defaults to `False`, so **`--set_uniform` must be passed explicitly**. Omitting it
silently runs two-level (dense) FiCS and saves a JSON whose tag says `setuniform`.

Sparse_FiCS shares the identical per-set score `φ_q(S)` and identical top-`B` SAM proposals
as two-level FiCS; only the per-pixel map differs.

| | Two-level FiCS | Sparse_FiCS |
|---|---|---|
| Sets scored | coarse grid + top-`B` SAM proposals | top-`B` SAM proposals only |
| Coarse grid | 64×64 (IN) / 32×32 (CUB) | **none** — early return before coarse path |
| Refine blocks | 8×8 inside top-`B` union | none |
| Per-pixel assignment | block-constant per coarse/refine block | mask-constant per selected SAM mask |
| Nonzero support | every pixel | union of top-`B` masks only |
| Selection (`top_idx`) | `argsort(abs(φ_q(S)))[:B]` | **identical** |
| Set function `φ_q` | zero-fill FiCS | **identical** |

**Why two variants.** Two-level FiCS is the recommended default: the dense map is the honest
object for ROAD_AOPC, which removes and imputes pixels across the whole image. Sparse_FiCS is
the matched comparator for set-based baselines (H-Sets, Archipelago, MoXI): same set budget,
same SAM proposals, comparable sparsity, so sparsity and per-pixel faithfulness are not
confounded by map density.

The two variants share `φ_q` and the top-`B` selection, so **Harsanyi decomposition, top-`B`
selection Jaccard, and Set-ROAD / Set-AOPC are identical for FiCS and Sparse_FiCS**. The
choice affects the per-pixel map, not the set-level attribution.

**Harsanyi residual.** The per-pixel map `M` is not forced to be set-consistent with `φ_q(S)`;
the residual `φ_q(S) − Σ_{j∈S} M_j` is the Harsanyi interaction (synergy if > 0, redundancy
if < 0).

---

## Theory and appendix-backed guarantees

FiCS satisfies the following properties for any in-filling distribution (Proposition 3.4):
nullity, chain rule, sign consistency, monotonicity in `q`, anonymity, and the Harsanyi
decomposition. For selected sets, the gap between the joint score and the sum of individual
scores is exactly minus the sum of the Harsanyi interaction dividends (Proposition 3.7); for
`B=5` this costs `2^B − B − 1 = 26` extra forward passes.

Appendix-backed points relevant to this implementation:

- **In-filling bounds.** Theorem B.5 gives Lipschitz and bounded-Hessian bounds for zero,
  noisy-linear, mean, and noise fills relative to the data-consistent fill `q_*`. The
  Lipschitz part is Theorem 3.6 in the main paper.
- **Rendered-map defect.** Theorem C.1 characterises the set-consistency defect of the
  two-level pixel map. Refined cells are exact; coarse cells that meet the refined union can
  have a nonzero defect, which is the interaction residual of their refined cells.
- **Synthetic checks.** Appendix G tests the fill bounds on Gaussian data where `q_*` is
  closed-form; Appendix H tests interaction recovery with planted couplings. Appendix H also
  shows that part of a log-probability dividend can come from the softmax link alone, so
  nonzero FiCS dividends should be interpreted as dividends of the log-probability game, not
  as feature interactions in the logit game.
- **Fill sensitivity.** Switching practical fills changes ROAD_AOPC by at most about 0.025 in
  the reported experiments, but Appendix H/Fig. 12 notes that zero-fill pair dividends can
  differ from `q_*` dividends in correlated, confident regimes. Treat aggregate ROAD stability
  and dividend stability as separate questions.

---

## Metrics

All three metrics are computed on the **same 1000 correctly-classified samples per
(dataset, model)** and the **same pixel map `M`**. The metric code is identical to
`scripts/hsets_metrics.py`.

### 1. Gini index (sparsity, higher = sparser)

For attribution vector `φ(x) ∈ ℝᵈ` with `|φ|` sorted ascending:

```
G(φ) = 1 − 2 Σ_{k=1}^{d}  |φ|_(k) / ‖φ‖₁  ·  (d − k + 0.5)/d
```

Range [0,1]. `G=1` = single nonzero pixel; `G=0` = uniform.

### 2. ROAD_AOPC (faithfulness under removal, higher = more faithful)

Iteratively remove the top-`k` most attributed pixels, impute with **noisy linear imputation**
(`σ = 0.01`, Rong et al. 2022), and measure the drop in **classification accuracy** on the
true class:

```
ROAD_AOPC = (1/(L+1)) Σ_{k=1}^{L} [ acc(x⁰) − acc(xᵏ) ]
```

Higher = a sharper accuracy drop under removing the top-ranked pixels = a more faithful
attribution.

### 3. Faithfulness Correlation (higher = more faithful)

Sample random pixel subsets `S ⊆ [d]`, replace with the zero baseline, and measure the
Pearson correlation between the **average attribution** on `S` and the **change in the
predicted logit**:

```
FC = ρ_Pearson ( {mean_{j∈S} φ_j},  { f_y(x) − f_y(x_S) } )
```

Uniform subset size `|S| = 20% · d`; 10 subsets per image; pooled across 1000 images.

**Important:** ROAD_AOPC and FC measure different notions of faithfulness. FiCS aligns with
ROAD_AOPC because both use the zero/noisy-linear counterfactual. Per-pixel correlation
methods align more closely with FC. Neither metric is universally "correct".

---

## Results

These are the headline README tables. The authoritative appendix breakdown is in the
supplementary material; see [Appendix table index](#appendix-table-index).

All numbers are **mean ± std across 5 seeds × 1000 samples**. H-Sets reference values are the
paper-reported figures.

### ROAD_AOPC (higher is better)

| Dataset  | Model       | FiCS                | Sparse_FiCS      | H-Sets (paper) |
|----------|-------------|---------------------|------------------|----------------|
| CUB      | VGG16       | **0.748 ± 0.002**   | 0.712 ± 0.003    | 0.65 ± 0.00    |
| CUB      | ResNet101   | **0.766 ± 0.001**   | 0.671 ± 0.005    | 0.63 ± 0.01    |
| CUB      | DenseNet121 | **0.766 ± 0.003**   | 0.679 ± 0.003    | 0.65 ± 0.00    |
| CUB      | MobileNetV3 | **0.758 ± 0.002**   | 0.665 ± 0.007    | 0.60 ± 0.00    |
| ImageNet | VGG16       | **0.656 ± 0.004**   | 0.567 ± 0.007    | 0.34 ± 0.01    |
| ImageNet | ResNet101   | **0.611 ± 0.009**   | 0.520 ± 0.008    | 0.26 ± 0.02    |
| ImageNet | DenseNet121 | **0.623 ± 0.004**   | 0.526 ± 0.006    | 0.38 ± 0.01    |
| ImageNet | MobileNetV3 | **0.578 ± 0.008**   | 0.512 ± 0.009    | 0.37 ± 0.01    |

### Gini (sparsity; higher = sparser)

| Dataset  | Model       | FiCS          | Sparse_FiCS         | H-Sets (paper) |
|----------|-------------|---------------|---------------------|----------------|
| CUB      | VGG16       | 0.901 ± 0.002 | **0.950 ± 0.000**   | 0.93 ± 0.02    |
| CUB      | ResNet101   | 0.788 ± 0.003 | **0.939 ± 0.001**   | 0.92 ± 0.02    |
| CUB      | DenseNet121 | 0.778 ± 0.003 | **0.939 ± 0.001**   | 0.91 ± 0.02    |
| CUB      | MobileNetV3 | 0.774 ± 0.003 | **0.935 ± 0.001**   | 0.89 ± 0.02    |
| ImageNet | VGG16       | 0.752 ± 0.003 | 0.909 ± 0.003       | **0.95 ± 0.01**|
| ImageNet | ResNet101   | 0.771 ± 0.002 | 0.913 ± 0.000       | **0.98 ± 0.01**|
| ImageNet | DenseNet121 | 0.755 ± 0.001 | 0.908 ± 0.001       | **0.94 ± 0.01**|
| ImageNet | MobileNetV3 | 0.762 ± 0.002 | 0.899 ± 0.001       | **0.95 ± 0.01**|

### Faithfulness Correlation (higher = more faithful)

| Dataset  | Model       | FiCS              | Sparse_FiCS       | H-Sets (paper)      |
|----------|-------------|-------------------|-------------------|---------------------|
| CUB      | VGG16       | 0.070 ± 0.005     | 0.085 ± 0.009     | **0.124 ± 0.137**†  |
| CUB      | ResNet101   | 0.052 ± 0.003     | 0.033 ± 0.005     | **0.123 ± 0.145**†  |
| CUB      | DenseNet121 | **0.071 ± 0.010** | 0.058 ± 0.005     | 0.029 ± 0.126†      |
| CUB      | MobileNetV3 | 0.054 ± 0.003     | 0.037 ± 0.006     | **0.128 ± 0.119**†  |
| ImageNet | VGG16       | 0.026 ± 0.007     | **0.027 ± 0.008** | 0.009 ± 0.122†      |
| ImageNet | ResNet101   | 0.016 ± 0.007     | 0.014 ± 0.008     | **0.251 ± 0.081**   |
| ImageNet | DenseNet121 | 0.021 ± 0.006     | 0.015 ± 0.005     | **0.034 ± 0.135**†  |
| ImageNet | MobileNetV3 | 0.017 ± 0.004     | 0.013 ± 0.003     | **0.021 ± 0.143**†  |

† H-Sets std ≥ mean; the 95% CI includes zero, so the point estimate is not statistically
distinguishable from zero. Only the **ImageNet ResNet101** row shows a statistically reliable
H-Sets FC win. FiCS and Sparse_FiCS values have std < mean on every row, so their CIs exclude
zero. **Bold = highest point estimate per row**, but see the interpretation below.

**Interpretation.**

- **FiCS wins ROAD_AOPC on all 8 configs.** This is expected: FiCS answers the same "what if
  we remove this set?" question that ROAD measures.
- **FiCS produces less concentrated maps (Gini ~0.75–0.90) than H-Sets (~0.89–0.98).** This
  reflects ImageNet's distributed decision structure. H-Sets' architectural sparsity forces
  concentration that FiCS's block-based map does not reproduce.
- **FiCS loses FC on most configs.** FC measures per-pixel logit correlation; FiCS produces
  block-constant maps that do not track per-pixel gradients well.
- **Sparse_FiCS dominates H-Sets on CUB:** at matched set budget (`B=5`) it is both sparser
  (Gini 0.935–0.950 vs 0.89–0.93) and more faithful (ROAD 0.665–0.712 vs 0.60–0.65) on all
  four CUB models. On ImageNet, H-Sets is about 0.04 sparser; the `top_B` ablation shows
  Sparse_FiCS still wins ROAD at matched Gini (`B=1–3`), so the sparsity–faithfulness Pareto
  frontier does not pass through H-Sets.

### Interaction and shortcut summary

From the appendix interaction analysis (Sec. E.2; Tabs. 7–14):

- Across four CNNs, **69% to 97% of pairs of selected regions interact**.
- Ranking regions by the sum of their parts would change the top five in **82% to 98%** of
  images.
- On **DecoyMNIST**, **88%** of top-ranked sets fall on the planted shortcut once the model
  relies on it, and the interaction fraction drops from **0.85 to 0.35**.
- The exact interaction decomposition costs `2^B − B − 1` extra evaluations; for `B=5` this
  is 26 forward passes.

---

## Appendix table index

The supplementary material contains the full tables and ablations. This README keeps the
headline tables; use the appendix for exact per-table numbers.

| Appendix item | Contents |
|---|---|
| Tab. 6 | Comparison with LRP and DeepLIFT |
| Tabs. 7–14 | Full interaction analysis: signs, stability of `η`, confidence/correctness, within/between masks, effect of ignoring interactions, DecoyMNIST, scope |
| Tabs. 15–23 | Ablations: in-filling distribution, number of masks, SAM proposals/rendering, ranking key, coarse/refinement block sizes, SAM thresholds, runtime, number of evaluation images |
| Tabs. 24–25, Figs. 3–6 | Synthetic in-filling bounds on Gaussian data where `q_*` is closed-form |
| Tab. 26, Figs. 7–8 | Softmax-link calibration for log-probability dividends |
| Tab. 28, Figs. 9–10 | Ground-truth interaction recovery with planted positive/negative couplings |
| Tab. 29, Fig. 11 | FiCS singleton rank vs. leave-one-out logit-drop ordering |
| Fig. 12 | Zero-fill pair dividends vs. `q_*` dividends in a correlated, confident regime |

---

## Hyperparameters

Locked after ablation (see `cache/itf_ablations/` after running ablations).

| Param | Value | Range tested | Effect | Rationale |
|---|---|---|---|---|
| `coarse_size` (ImageNet) | **64** | 8, 32, 48, 64, 96, 128, 224 | Gini peaks at 48–64; collapses to 0.15 at 224 | Saves 4× cost vs 32 with same Gini |
| `coarse_size` (CUB) | **32** | 8, 32, 48, 64 | CUB has strong per-part evidence; 32×32 captures it | Validated in ablation grid |
| `top_B` | **5** | 1, 5, 9 | tb1 drifts corr +0.027; tb9 plateaus | Matches H-Sets' set budget |
| `block_size` (refine) | **8** | 4, 8, 16 | bs16 drifts corr +0.048; bs4 4× slower for no gain | Standard choice |
| `sampler` (fill) | **zero** | zero, mean, noise, noisy_linear | Zero fill is deterministic (MC=1) and matches the removal-based baseline | Apples-to-apples vs H-Sets |
| `signed` | **abs** | abs, signed | Within noise on CUB | Matches H-Sets' non-negative attribution |
| `K_sets`, `K_blocks` | **1** | not meaningful for zero fill | — | MC budget for stochastic fills only |
| `num_samples` | **1000** per seed | — | — | Matches H-Sets protocol |
| `sample_seed` | **42, 43, 44, 45, 46** | — | 5 independent runs | Std across seeds only; zero fill is deterministic |
| `set_uniform` | **False** | boolean flag | Enables Sparse_FiCS construction | Apples-to-apples with H-Sets |

When `--set_uniform` is passed, `coarse_size`, `block_size`, and `hierarchy` are silently
ignored — the pipeline returns before those code paths. This is correct behavior; see
*Method → Sparse_FiCS*.

**Consequence of the locks:** the pipeline is fully deterministic given a sample pool. All
reported std values reflect only variation between the 5 sample pools, not attribution noise.

---

## Repository Structure

```
.
├── configs/default.py                 # normalization, hyperparams, paths
├── hsets/                             # only if run_itf.py imports it
│   ├── hessian_idg.py                 # provides _get_sam() lazy SAM loader
│   ├── attributions.py
│   └── modify_relu.py
├── scripts/
│   ├── check_accuracy.py              # load_*_model, val_transform(dataset=...)
│   ├── hsets_metrics.py               # gini, road_aopc, faithfulness_corr, to_2d
│   └── sample_correct.py              # --num_iterations, --seed
├── run_itf.py                         # two-level FiCS (dense map); legacy filename
├── run_sparse_itf.py                  # FiCS + Sparse_FiCS; requires --set_uniform
├── run_itf_5runs.sh                   # 4-GPU driver: 5 seeds × 8 configs (dense)
├── aggregate_itf_5runs.py             # reads JSONs, prints FiCS + Sparse_FiCS + H-Sets
├── requirements.txt
├── datasets/                          # empty; see Download section
├── checkpoints/                       # empty; see Download section
├── sam_vit_h_4b8939.pth               # empty; see Download section
├── cache/                             # generated; result JSONs and caches go here
├── logs/                              # generated; driver logs go here
└── LICENSE
```

The previous `cache/itf_*` result JSONs and `logs/itf_5runs_*` files have been deleted.
Regenerate them with the commands below.

---

## Setup

### 1. Create environment

```bash
conda create -n hsets python=3.10 -y
conda activate hsets

# PyTorch FIRST (must match CUDA — change cu118 to your version)
conda install pytorch torchvision torchaudio pytorch-cuda=11.8 \
              -c pytorch -c nvidia -y

# Everything else
pip install -r requirements.txt
```

### 2. Set environment variable

```bash
export SAM_CHECKPOINT=$HOME/checkpoints/sam_vit_h_4b8939.pth
echo 'export SAM_CHECKPOINT=$HOME/checkpoints/sam_vit_h_4b8939.pth' >> ~/.bashrc
```

### 3. Verify

```bash
python -c "import torch, numpy, captum, quantus, cv2; from segment_anything import sam_model_registry; \
print(f'torch={torch.__version__}  numpy={numpy.__version__}  cuda={torch.cuda.is_available()}')"
```

Requires `numpy < 2.0`. If you see `numpy 2.x`, run `pip install 'numpy<2.0'`.

---

## Downloading Datasets

`datasets/` is empty in the repository. You must download both datasets.

### ImageNet (ILSVRC2012 validation set)

The official site is unreliable. Use the SJTU mirror.

```bash
mkdir -p datasets/imagenet/val
cd datasets/imagenet

# ~6.7 GB
wget https://medialab.sjtu.edu.cn/files/CoFAI-share/data/ILSVRC2012_img_val.tar

# Alternative: Academic Torrents
#   https://academictorrents.com/details/5d6d0df7ed81efd49ca99ea4737e0ae5e3a5f2e5

tar -xf ILSVRC2012_img_val.tar -C val

# Reorganize 50,000 flat files into 1,000 WordNet-ID class folders
cd val
wget -qO- https://raw.githubusercontent.com/soumith/imagenetloader.torch/master/valprep.sh | bash
cd ../..

# Verify
find datasets/imagenet/val -name '*.JPEG' | wc -l       # must equal 50000
find datasets/imagenet/val -maxdepth 1 -type d | wc -l  # must equal 1001
ls datasets/imagenet/val/n01440764/ | head -1           # must show a JPEG
```

Delete the tar after extraction: `rm datasets/imagenet/ILSVRC2012_img_val.tar`.

### CUB-200-2011

```bash
mkdir -p datasets/cub
cd datasets

# ~1.2 GB
wget https://data.caltech.edu/records/65de6-vp158/files/CUB_200_2011.tgz
tar -xzf CUB_200_2011.tgz
mv CUB_200_2011 cub_raw

# Use the official test split (5,794 images) as `val/`
python - <<'PY'
import os, shutil

SRC = "datasets/cub_raw"
DST = "datasets/cub/val"

id2path, id2train = {}, {}
with open(os.path.join(SRC, "images.txt")) as f:
    for line in f:
        i, p = line.strip().split(" ", 1); id2path[int(i)] = p
with open(os.path.join(SRC, "train_test_split.txt")) as f:
    for line in f:
        i, t = line.strip().split(); id2train[int(i)] = int(t)

n = 0
for i, is_train in id2train.items():
    if is_train:
        continue
    rel = id2path[i]
    dst = os.path.join(DST, rel)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copy2(os.path.join(SRC, "images", rel), dst)
    n += 1
print(f"Copied {n} images to {DST} (expect 5794)")
PY

# Verify
find datasets/cub/val -name '*.jpg' | wc -l        # must equal 5794
find datasets/cub/val -maxdepth 1 -type d | wc -l  # must equal 201
```

Delete the raw folder after extraction: `rm -rf datasets/cub_raw datasets/CUB_200_2011.tgz`.

---

## Downloading SAM and Model Checkpoints

### SAM ViT-H

```bash
mkdir -p checkpoints
wget -O checkpoints/sam_vit_h_4b8939.pth \
    https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth
# ~2.4 GB
```

Confirm `$SAM_CHECKPOINT` points at it.

### Model Checkpoints

- **ImageNet**: torchvision `pretrained=True` weights auto-download on first call. ~500 MB per
  model, cached under `~/.cache/torch/`.
- **CUB**: 4 fine-tuned checkpoints needed. Obtain via release assets, `scripts/finetune_cub.py`
  (Recipe C: SGD + differential LR, 50 epochs), or the paper's training recipe.

Expected accuracy after fine-tuning:

- VGG16 ≈ 71–72%
- ResNet101 ≈ 80–81%
- DenseNet121 ≈ 80–81%
- MobileNetV3 ≈ 75–76%

Place under `checkpoints/cub_{vgg16,resnet101,densenet121,mobilenet_v3_large}.pth`.

---

## Running the Pipeline

### Quick check — 20 samples, ~3 min

```bash
cd ~/H-Sets
conda activate hsets
export SAM_CHECKPOINT=$HOME/checkpoints/sam_vit_h_4b8939.pth

CUDA_VISIBLE_DEVICES=0 python run_itf.py \
    --dataset cub --model vgg16 --num_samples 20 \
    --hierarchy two-level --coarse_size 32 --top_B 5 --block_size 8 \
    --seed 42 --tag smoke_test
```

For Sparse_FiCS, use `run_sparse_itf.py` with `--set_uniform`:

```bash
CUDA_VISIBLE_DEVICES=0 python run_sparse_itf.py \
    --dataset cub --model vgg16 --num_samples 20 \
    --set_uniform --top_B 5 \
    --seed 42 --tag smoke_test_setuniform
```

**Two differences from the dense run:**

1. `run_sparse_itf.py` (not `run_itf.py`) — the two-level script does not accept
   `--set_uniform`.
2. `--set_uniform` is mandatory; `run_sparse_itf.py`'s default is `False`, so omitting it
   silently produces a dense map.

Output schema is identical to the two-level run. Expect a **higher Gini** (fewer nonzero
pixels) and a **slightly lower ROAD** (sparse maps cannot rank pixels outside the masks).

Expected output:

```
  [  5/ 20] gini=0.9xxx road=0.xxxx corr=0.xxxx  (X.Xs/img, ETA X.Xmin)
  [ 20/ 20] ...
  computed 20/20 (skipped 0 all-zero maps)

FiCS cub/vgg16  tag=smoke_test  N=20
============================================================
  gini    +0.9xxx ± 0.xxxx
  road    +0.6xxx ± 0.xxxx
  corr    +0.0xxx ± 0.xxxx
Saved cache/itf_cub_vgg16_smoke_test.json
```

### Aggregate results after a run

The repository does not ship result caches. After running the pipeline:

```bash
python aggregate_itf_5runs.py
```

This reads generated `cache/itf_*_seed*_*.json` files and prints FiCS and Sparse_FiCS
columns against the H-Sets paper reference. Missing variants show as `—`, so you can
aggregate a partial sweep without crashing.

### Reproduce the full dense FiCS 5-run sweep (~12 h on 4 GPUs)

```bash
cd ~/H-Sets
conda activate hsets
export SAM_CHECKPOINT=$HOME/checkpoints/sam_vit_h_4b8939.pth
mkdir -p logs cache/itf_5runs
pkill -f "run_itf.py" 2>/dev/null; sleep 2

nohup bash -c "IMG_CS=64 CUB_CS=32 ./run_itf_5runs.sh" \
    > logs/itf_5runs_master.log 2>&1 &
echo $! > logs/itf_5runs.pid
```

### Reproduce the Sparse_FiCS 5-run sweep (~8 h on 4 GPUs with pools/SAM cached)

Sparse_FiCS is about 10× cheaper per image, so the total is dominated by the 4-model parallel
schedule rather than by Sparse_FiCS's own cost.

```bash
cd ~/H-Sets && conda activate hsets
export SAM_CHECKPOINT=$HOME/checkpoints/sam_vit_h_4b8939.pth
mkdir -p logs

for spec in "0:vgg16" "1:resnet101" "2:densenet121" "3:mobilenet_v3_large"; do
  gpu="${spec%%:*}"; m="${spec##*:}"
  ( for ds in imagenet cub; do for seed in 42 43 44 45 46; do
      out="cache/itf_${ds}_${m}_seed${seed}_setuniform.json"
      [ -f "$out" ] && { echo "[GPU$gpu] SKIP $ds/$m/seed$seed"; continue; }
      echo "[GPU$gpu] START $ds/$m/seed$seed"
      CUDA_VISIBLE_DEVICES=$gpu python run_sparse_itf.py \
        --dataset "$ds" --model "$m" --num_samples 1000 \
        --set_uniform --top_B 5 \
        --seed "$seed" --tag "seed${seed}_setuniform" \
        > "logs/itf_${ds}_${m}_seed${seed}_setuniform.log" 2>&1
      echo "[GPU$gpu] END $ds/$m/seed$seed exit=$?"
  done; done ) > "logs/setuniform_gpu${gpu}.log" 2>&1 &
done
wait
echo "=== ALL 40 CONFIGS COMPLETE $(date) ==="
```

**With regenerated pools/SAM caches: ~10–12 h.**
**Cold run, no caches (regenerate all): ~16–18 h total.**

Monitor progress:

```bash
for g in 0 1 2 3; do
  done_n=$(grep -c "END " logs/setuniform_gpu$g.log 2>/dev/null || echo 0)
  cur=$(grep -oE "START [a-z0-9/_]+" logs/setuniform_gpu$g.log 2>/dev/null | tail -1)
  printf "  GPU%s: %2d/10 done | %s\n" "$g" "$done_n" "${cur:-launching}"
done
```

After completion:

```bash
python aggregate_itf_5runs.py
```

If `aggregate_itf_5runs.py` has not been updated to handle Sparse_FiCS, use this inline
aggregator — it filters on the `_setuniform` tag suffix and computes pool-level std:

```bash
python - <<'PY'
import glob, json, statistics as st
from collections import defaultdict
rows = defaultdict(dict)
for f in glob.glob("cache/itf_*_seed*_setuniform.json"):
    d = json.load(open(f)); rows[(d["dataset"], d["model"])][d["seed"]] = d
for (ds, m), by_seed in sorted(rows.items()):
    for k in ("gini", "road", "corr"):
        vals = [by_seed[s][k]["mean"] for s in sorted(by_seed)]
        print(f"{ds:8s} {m:20s} {k:5s}  mean={st.mean(vals):+.4f}  std(5 pools)={st.stdev(vals):.4f}")
PY
```

### Regenerate sample pools (only if missing)

```bash
for ds in imagenet cub; do
  for m in vgg16 resnet101 densenet121 mobilenet_v3_large; do
    n=$(ls cache/${ds}_${m}/samples_seed*.json 2>/dev/null | wc -l)
    if [ "$n" -lt 5 ]; then
      python scripts/sample_correct.py --dataset $ds --model $m --num_iterations 5 --seed 42
    fi
  done
done
```

~25 min, produces 40 files.

---

## Ablations

Pre-computed ablations go in `cache/itf_ablations/` after running the scan. The appendix
contains the full ablation tables (Tabs. 15–23).

| Ablation | Values | Finding |
|---|---|---|
| `coarse_size` | 8, 32, 48, 64, 96, 128, 224 | Gini peaks at 48–64; collapses at 224 |
| `top_B` | 1, 5, 9 | tb1 drifts corr +0.027; tb9 plateaus |
| `block_size` | 4, 8, 16 | bs16 drifts corr +0.048; bs4 4× slower for no gain |
| `signed` | abs, signed | Within noise on CUB |

To reproduce a dense-FiCS ablation:

```bash
CUDA_VISIBLE_DEVICES=0 python run_itf.py \
    --dataset cub --model vgg16 --num_samples 20 \
    --coarse_size 48 --tag ablation_cs48
```

For ablations on **Sparse_FiCS**, only `--top_B` and `--signed` affect the output —
`--coarse_size`, `--block_size`, and `--hierarchy` are silently ignored under
`--set_uniform`. Example:

```bash
CUDA_VISIBLE_DEVICES=0 python run_sparse_itf.py \
    --dataset cub --model vgg16 --num_samples 200 \
    --set_uniform --top_B 3 \
    --seed 42 --tag ablation_setuniform_tb3
```

`--set_uniform` must be passed explicitly; `run_sparse_itf.py`'s default is `False`.

The `top_B` sweep on Sparse_FiCS backs the "matched sparsity" claim in the results table:
at `B=1–3`, Sparse_FiCS's ImageNet Gini rises to H-Sets' level (0.95–0.97) while its ROAD
stays above H-Sets' 0.26–0.38.

---

## Troubleshooting

### `AssertionError: attribution vector all zero` (Quantus)

A sample produced a fully zero attribution map. **Not fatal.** The driver patches skip these
and prints `skipped N all-zero maps`. If skip rate exceeds 5% on a config, coarse block size
is too small — bump it.

### `FileNotFoundError: cache/imagenet_vgg16/samples_seed42.json`

Run `python scripts/sample_correct.py --dataset imagenet --model vgg16 --num_iterations 5 --seed 42`.

### `FileNotFoundError: sam_vit_h_4b8939.pth`

`export SAM_CHECKPOINT=/path/to/sam_vit_h_4b8939.pth` is not set.

### `RuntimeError: derivative for aten::hardsigmoid_backward is not implemented`

Only applies to H-Sets' Hessian computation, not FiCS. FiCS uses only forward passes.

### ImageNet accuracy is 65% not 71%

Wrong normalization. Ensure `configs/default.py` has
`normalize_mean["imagenet"] = [0.485, 0.456, 0.406]`, and that `val_transform(dataset="imagenet")`
is called with the `dataset=` argument.

### `RuntimeError: expected scalar type Float but found Half`

`--fp16` crashes on the VGG16 classifier. **fp16 is not supported**; use fp32 (default).

### Full-run hangs on ResNet101

Does not apply to FiCS — FiCS is forward-only. Only H-Sets suffers the `retain_graph` /
Hessian BFS bug on skip-connection architectures.

### Sparse_FiCS returns an all-zero map

Occurs when every SAM proposal scores `φ_q(S) ≤ 0` on the predicted class — common on very
confident models with small proposals. The driver counts these as skips; if the skip rate
exceeds ~5% on a config, either raise `top_B` or lower `pred_iou_thresh` in
`get_sam_proposals`. Do **not** switch to `--signed`; it changes the ranking key and breaks
comparability with the unsigned H-Sets baseline.

### `aggregate_itf_5runs.py` shows `—` for Sparse_FiCS columns

Either the Sparse_FiCS sweep has not been run yet, or the JSONs were deleted. Regenerate them
with the Sparse_FiCS sweep above. The repository no longer ships these caches.

---

## Citation

If you use this code, please cite FiCS and the base H-Sets framework it is benchmarked against.
The code identifiers retain the legacy `ITF` name for anonymity/history.

```bibtex
@misc{fics2026,
  title  = {FiCS: Faithful Set-Level Attribution via Counterfactual Signals},
  year   = {2026},
  note   = {Reference implementation; code uses legacy ITF identifiers}
}

@inproceedings{hsets2026,
  title     = {H-Sets: Hessian-Guided Discovery of Set-Level Feature Interactions in Image Classifiers},
  author    = {Mehrotra, Ayushi and Bhusal, Dipkamal and Clifford, Michael and Rastogi, Nidhi},
  booktitle = {CVPR},
  year      = {2026}
}

@inproceedings{road2022,
  title     = {A Consistent and Efficient Evaluation Strategy for Attribution Methods},
  author    = {Rong, Yao and Leemann, Tobias and Borisov, Vadim and Kasneci, Gjergji and Kasneci, Enkelejda},
  booktitle = {ICML},
  year      = {2022}
}
```

---

## License

MIT
