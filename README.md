# Adaptive Learned-CG Receiver for Massive MIMO-OFDM

This repository implements and evaluates an adaptive Conjugate Gradient (CG) detector for 16×64 Massive MIMO-OFDM receivers under 3GPP Clustered Delay Line (CDL) channel domain shift.

Instead of replacing classical signal processing with a black-box neural network, the receiver keeps the regularized MMSE linear system and the classical CG solver intact. Lightweight learning is used only to warm-start the solver and to adjust the number of CG iterations (`K ∈ {16, 32, 64}`) based on channel difficulty and domain shift.

## Why adaptive CG depth?

In MIMO-OFDM detection, the receiver solves a regularized MMSE system across every subcarrier, OFDM symbol, and channel realization:

$$(\hat{\mathbf{H}}^H \hat{\mathbf{H}} + \sigma^2 \mathbf{I})\hat{\mathbf{x}} = \hat{\mathbf{H}}^H \mathbf{y}$$

Direct matrix inversion scales poorly as antenna counts grow. Conjugate Gradient avoids explicit inversion by solving the system iteratively, where the iteration count `K` directly sets the compute budget. Running a fixed high depth (such as `K = 64`) wastes iterations on well-conditioned channels, while a fixed low depth (`K = 32`) loses accuracy when channel conditions degrade or shift to a new propagation profile.

## How the receiver works

The detection pipeline in [`final_commented.ipynb`](final_commented.ipynb) runs in five gated stages and separates classical solver math from learned control:

1. **Classical MMSE & CG Backbone (not learned)**  
   Pilot-based Least Squares (LS) channel estimation with linear time-averaged interpolation produces $\hat{\mathbf{H}}$, which defines the MMSE system $(\mathbf{A}, \mathbf{b})$. The CG recursion itself is standard and untouched.
2. **Guarded Learned Warm-Start**  
   An 8-parameter diagonal/Jacobi module takes diagonal MMSE cues, a residual term, and noise variance to propose an initial vector $\mathbf{x}^{(0)}$ (conservatively blended with $\gamma = 0.20$). A residual guard compares its MMSE residual norm against $\mathbf{x}^{(0)} = \mathbf{0}$ and falls back to zero initialization if the learned start makes the residual worse.
3. **Restricted Support-Set Adaptation**  
   First-order MAML (FOMAML) updates only those 8 warm-start parameters on a small support set from the target domain, then freezes them before evaluation.
4. **Domain-Shift & Residual-Risk Signals**  
   A small Wasserstein critic scores feature-distribution mismatch between source profiles (`CDL-A`, `CDL-B`) and target profiles (`CDL-C`, `CDL-D`). These shift scores are paired with CG residual-risk diagnostics (residuals at `K = 16` and `K = 32`, reduction ratio $r_{32}/r_{16}$, and time-frequency variation).
5. **Frozen Grow-Prune-Hold Policy**  
   Using calibrated, frozen thresholds, a rule-based policy picks `K ∈ {16, 32, 64}` per batch at inference time without updating any weights during SNR evaluation.

## Simulation setup

- **Library:** TensorFlow + Sionna (`0.19.1`), NumPy (`1.26.4`), SciPy (`1.13.1`), Matplotlib (`< 3.11`)
- **MIMO & OFDM Grid:** `16` transmit antennas, `64` receive antennas, `64` subcarriers, `10` OFDM symbols, `3.5 GHz` carrier, `100 ns` delay spread
- **Modulation:** `16-QAM` (uncoded physical-layer baseline)
- **Channel Estimation:** Pilot-based LS with `lin_time_avg` interpolation and error-aware MMSE regularization
- **Source Domains:** `CDL-A`, `CDL-B` (`0.5–3.0 m/s`)
- **Target / Stress Domains:** `CDL-C`, `CDL-D` (`0.5–3.0 m/s`, plus `30–120 m/s` high-mobility stress cases)
- **SNR Grid:** `0, 5, 10, 15, 20 dB`

## Results

### 1. Physical-validity gate across CDL domains

Before comparing detectors, each domain is checked to verify that the classical LS/MMSE and `CG64` baselines actually improve with SNR (positive NMSE rolloff from `0` to `20 dB`):

| Domain | Role | LS/MMSE Rolloff | Classical CG64 Rolloff | Status |
| :--- | :--- | :---: | :---: | :--- |
| `CDL-A` | Source | 6.65 dB | 6.34 dB | Valid (in main average) |
| `CDL-B` | Source | 2.70 dB | 2.70 dB | Valid (in main average) |
| `CDL-C` | Target | 13.45 dB | 13.45 dB | Valid (in main average) |
| `CDL-D` | Stress target | −1.71 dB | −1.71 dB | Excluded from main average (LS-CSI failure) |

### 2. Accuracy vs. compute on valid domains (`CDL-A`, `CDL-B`, `CDL-C`)

Compute saving is measured algorithmically as $1 - \bar{K}/64$, since matrix-vector products scale linearly with CG depth `K`:

| Detector | Average `K` | Mean Gap to CG64 | Algorithmic Compute Saving |
| :--- | :---: | :---: | :---: |
| Classical CG64 | 64.00 | 0.000 dB | 0.0% |
| Classical CG32 | 32.00 | 0.696 dB | 50.0% |
| Fixed source warm-start CG32 | 32.00 | 0.646 dB | 50.0% |
| **Full CDL-domain adaptive learned-CG** | **44.16** | **0.107 dB** | **31.0%** |
| Oracle adaptive-`K` (upper bound) | 42.74 | 0.010 dB | 33.2% |

- On the source domains, the full adaptive receiver stays within **0.055 dB** of `CG64` on `CDL-A` (avg `K = 42.88`) and has an essentially **0 dB** gap on `CDL-B` (avg `K = 44.80`).
- On the shifted valid target domain (`CDL-C`), it stays within **0.267 dB** of `CG64` at an average depth of `44.80` (~30% compute saving).
- Across `CDL-A`, `CDL-B`, and `CDL-C`, the full receiver averages a **7.55 dB** NMSE rolloff (`6.35 dB`, `2.70 dB`, and `13.58 dB` respectively).
- Uncoded BER checks at `20 dB` SNR track the NMSE results (`0.0698` vs. `0.0699` for `CG64` on `CDL-A`, and essentially `0` on `CDL-B` and `CDL-C`).

### 3. Adaptive depth behavior

The frozen policy does not collapse to a single fixed depth. Across logged valid-domain evaluations, it selects all three levels:
- **`K = 16`:** 18 cases (low-risk)
- **`K = 32`:** 252 cases (moderate / safe intermediate)
- **`K = 64`:** 180 cases (high residual risk or CDL domain-shift flag)

In total, the controller logs **68 grow (28.3%)**, **66 prune (27.5%)**, and **106 hold (44.2%)** decisions.

### 4. What actually drives the gain (ablation)

Testing components incrementally on the valid domains shows where the improvement comes from:

| Variant | Average `K` | Mean Gap to CG64 | Compute Saving |
| :--- | :---: | :---: | :---: |
| Fixed source warm-start CG32 | 32.00 | 0.646 dB | 50% |
| Source-only adaptive learned-CG | 31.36 | 0.647 dB | 51% |
| FOMAML target-adapted learned-CG (`K = 32`) | 32.00 | 0.649 dB | 50% |
| Wasserstein adaptive-`K` learned-CG | 44.16 | 0.108 dB | 31% |
| Full CDL-domain adaptive learned-CG | 44.16 | 0.107 dB | 31% |

Two honest takeaways from the ablation:
- **Adaptive depth is the main driver:** Moving from fixed or source-only depth selection to Wasserstein + residual-risk depth control drops the gap to `CG64` from `~0.65 dB` to `~0.11 dB`.
- **Isolated FOMAML impact is small here:** When `K` is pinned to `32`, FOMAML adaptation alone does not measurably close the gap (`0.649 dB` vs. `0.647 dB`, with target adaptation gain under `0.02 dB`). In addition, the Wasserstein critic alone achieves an AUC of `0.585` between source and target domains, meaning it works best as one thresholded risk signal alongside CG residual features rather than a standalone classifier.

### 5. Why `CDL-D` fails under LS-CSI (stress analysis)

Under LS channel estimation, `CDL-D` shows negative SNR rolloff (`−1.84 dB` for `LS-CG64`, mean NMSE `−7.31 dB`), so increasing CG iterations cannot fix it. When Perfect CSI is supplied instead, `CG64` recovers a `19.53 dB` rolloff and `−29.69 dB` mean NMSE:

| CDL-D Variant | Mean NMSE | Rolloff (`0 → 20 dB`) |
| :--- | :---: | :---: |
| Perfect-CSI MMSE | −29.69 dB | 19.52 dB |
| Perfect-CSI CG64 | −29.69 dB | 19.53 dB |
| LS / MMSE | −7.31 dB | −1.84 dB |
| LS-CG64 | −7.31 dB | −1.84 dB |

This confirms the `CDL-D` failure is a **channel-estimation and interpolation bottleneck**, not a breakdown of the CG solver.

## Limitations

- **Uncoded evaluation:** BER numbers are uncoded diagnostics; channel coding and BLER evaluation are needed for full link-level reliability claims.
- **Algorithmic compute vs. hardware latency:** The `31%` saving measures average CG iterations saved relative to `CG64`, not measured wall-clock runtime or GPU/ASIC power.
- **Single-seed results:** Reported metrics come from a single run without multi-seed confidence intervals.
- **Limited profile coverage:** Only 3GPP `CDL-A` through `CDL-D` profiles are tested.
- **CSI front-end sensitivity:** Difficult propagation conditions like `CDL-D` require stronger channel estimation (e.g., LMMSE or learned CSI refinement) rather than deeper CG loops.

## Running the notebook

1. Open [`final_commented.ipynb`](final_commented.ipynb) in Kaggle, Colab, or a local GPU environment.
2. Cell 1 pins `numpy==1.26.4`, `scipy==1.13.1`, `matplotlib<3.11`, and `sionna==0.19.1` with `TF_USE_LEGACY_KERAS=1` (skip Cell 1 if your local environment already matches).
3. For a quick end-to-end check before a full run, set `SMOKE_TEST = True` in the constants cell to reduce repetition counts and SNR grid density.
