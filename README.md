# E000038 — Low-rank plus Walsh-Hadamard head against Walsh-Hadamard, low-rank, Monarch and dense heads on CIFAR-10

<!-- BEGIN:index-row (copied from the index of the experimentsAI project) -->
This repository is one experiment of the [experimentsAI](https://github.com/TheVini/experimentsAI-core-public) project; its entry in the project index:

| Field | Value |
|---|---|
| Experiment | E000038 |
| Techniques | Walsh-Hadamard layer, low-rank layer, Monarch layer, structured sum (WHT + rank-1), independent tuning draws, equivalence testing (TOST) |
| References | [1], [2], [3], [4] |
| Pros / cons | + Pre-registered, matched-size comparison with 10 seeds per arm and independent tuning: the WHT + rank-1 head beats the rank-3 low-rank head by 3.92 pp (CI [+3.68, +4.16], d 16.2, Holm p < 0.0001) with 8% fewer head parameters (2 944 against 3 200), so the gain is not explained by head size; Equivalence shown between WHT + rank-1 and WHT within +-1.0 pp (TOST p = 0.0005): a rank-1 term does not close the gap to dense (+0.60 pp, with the WHT-only head 1.72 pp below dense and the sum 1.12 pp below); 0 of 100 final runs and 0 of 60 tuning trials diverged; the Monarch head is within 0.26 pp of the dense head (exploratory), which bounds what a structured head can reach in this trunk / − The 3.92 pp advantage over the low-rank head mostly reflects how weak a rank-3 head is (it is 5.04 pp below dense), not a large merit of the Hadamard term: the comparison does not separate the contributions of the WHT part and the rank-1 part; The rank-1 term adds only +0.60 pp to the WHT head, below the pre-registered 1.0 pp margin and below the expected size; the WHT + rank-1 head remains 1.12 pp below the dense head; The best learning rates of four of the five arms (0.0064 to 0.0087) are in the top 12% of the searched range (maximum 0.01), so the structured heads may be under-tuned; one dataset, one trunk, 30 epochs |
| Potential benefits | Says that if a head must have about 3 000 parameters, a fixed Walsh-Hadamard transform with a rank-1 correction is a much better choice than a rank-3 factorized layer on CIFAR-10, and that adding a rank-1 correction to a WHT head is not worth much |
| Processing time | 07:09:26 |
| Conclusion | H1 is supported through the comparison with the pure low-rank head, not through the comparison with the WHT head. At matched head size (2 944 against 3 200 parameters) the WHT + rank-1 head is +3.92 pp better than the rank-3 low-rank head (95% CI [+3.68, +4.16], Cohen's d 16.2, Holm p < 0.0001, verdict difference): 88.55% against 84.63%. Adding the rank-1 term to the WHT head gives +0.60 pp (CI [+0.39, +0.80], Holm p < 0.0001) and is classified equivalent within +-1.0 pp (TOST p = 0.0005), so the pre-registered expectation of about +1 pp is not met. Exploratory: the dense head is still better than the WHT + rank-1 head (-1.12 pp, CI [-1.29, -0.94]) and the WHT head (-1.72 pp); the Monarch head with 8 448 parameters per layer is within 0.26 pp of dense (89.41% against 89.67%). No run diverged. All numbers are for one convolutional trunk on CIFAR-10 with 10 seeds per arm. |
| Concluded on | 2026-12-25 |
| Fields that may benefit | efficient neural networks, structured matrices |
| Relevance at conclusion | 2.48 |
| Relevance at last commit | 2.48 |
| DOI (Zenodo) | [10.5281/zenodo.25643961](https://doi.org/10.5281/zenodo.25643961) (all versions); v1.0.0: [10.5281/zenodo.25643962](https://doi.org/10.5281/zenodo.25643962) |
| Hugging Face dataset | [Vigomba/experimentsAI-E000038](https://huggingface.co/datasets/Vigomba/experimentsAI-E000038) |
<!-- END:index-row -->

Author: Vinicius Gomes de Barros ([ORCID 0009-0008-5124-9603](https://orcid.org/0009-0008-5124-9603), [LinkedIn](https://www.linkedin.com/in/vinicius-g-9364885a/)).

Browse all published experiments on the Hugging Face Space: [Vigomba/experimentsAI](https://huggingface.co/spaces/Vigomba/experimentsAI).

Status: **concluded** · Concluded on: 2026-12-25 · ERS at conclusion: 2.48 · ERS at last commit: 2.48 · Total processing time: 07:09:26 (sum of all run durations in `logs/runs.jsonl`, smoke tests included; three groups ran in parallel, so the wall time was about 2 h 49 min) · New experiment (queue of 2026-12-25) · Plan pre-registered by commit `a202a88` (pushed to `origin/exp/E000038` before the first tuning run).

## 1. Intention and hypothesis

The Walsh-Hadamard (WHT) head D₂HD₁ has about 1k parameters per layer and, in E000013 and E000031, trails a dense head by about 1 pp on CIFAR-10. A WHT head can only apply a fixed mixing pattern between two diagonal scalings; a low-rank term B·A adds a few free directions. The question is whether the sum WHT + rank-1 closes the gap of the WHT-only head, and whether the sum is better than a pure low-rank head with about the same number of parameters (the right comparison: otherwise "more parameters" explains any gain). Low-rank plus diagonal is a known family (for example S4 uses diagonal plus low rank), so the novelty is only this head setting.

- **Arms (5), AdamW only:** `dense` (reference, 65 k head parameters); `wht` (D₂HD₁, fixed orthonormal WHT, learnable diagonals; 768 + 768 parameters per layer with bias); `lowrank` (rank 3: Linear(d,3)→Linear(3,d_out); 1 408 + 1 792); `wht_lr` (WHT layer + rank-1 term in parallel, y = D₂HD₁x + BAx + b; 1 408 + 1 536); `monarch` (Monarch layer, 16 blocks of 16 × 16 on the zero-padded input, y = P L Pᵀ R x; 8 448 + 8 448 parameters; it cannot be matched to the ~1k budget and is a larger reference). Head totals: `wht_lr` 2 944, `lowrank` 3 200 (+8.7%, in favor of the low-rank arm, so the matched comparison is conservative against the hypothesis).
- **Primary metric:** test accuracy (%) after 30 epochs; 10 seeds per arm.
- **Confirmatory family (Holm over 2, two-sided Welch, TOST margin ±1.0 pp), treatment minus baseline:** (1) `wht_lr` − `wht`; (2) `wht_lr` − `lowrank`. Rule: Holm-significant and |Δ| ≥ 1.0 pp → difference; TOST significant → equivalent; otherwise inconclusive.
- **H1:** at least one of the two differs by at least 1.0 pp. **H0:** both are equivalent within ±1.0 pp.
- **Exploratory (no correction):** every structured arm against `dense`; `lowrank` − `wht`; `wht_lr` − `monarch`; tuning summaries; seconds per run; divergence.
- **Expectation written before the run:** `wht_lr` > `wht` by about 1 pp; `wht_lr` and `lowrank` within 1 pp of each other (inconclusive or equivalent); `monarch` closest to `dense`.
- **Source of the question / literature (two real searches, 2026-12-25):** Hadamard layers replace 1×1 convolutions with a CIFAR-10 accuracy loss and no low-rank term (Pan et al. 2104.07085); additive low-rank plus sparse weights beat either alone (Hawkins et al. 2111.01697); structured layers need their own learning rates (Qiu et al. 2406.06248). No paper adding a low-rank term to a Walsh-Hadamard layer was found.

## 2. Methodology

### 2.1 Data and model
CIFAR-10 (163 MB; torchvision download on first use). Shared convolutional trunk of E000013/E000031 (four conv blocks, 128 features, identical across arms), swappable 2-layer head (128→256→256, each layer followed by BatchNorm and ReLU) and a linear classifier (256→10). Random crop and flip augmentation, bf16, OneCycle schedule, batch 256, 30 epochs.

### 2.2 Training and tuning (fixed before the first run, `configs/search_space.yaml`)
12 random-search trials per arm of learning rate in [3e-4, 1e-2], weight decay in [1e-5, 0.1] and head-init multiplier in [0.1, 3] (the E000031 ranges), **independent random draws per arm**, each **as long as the final run (30 epochs)**, tuning seed 1000 on a 45 000 / 5 000 split; the **3 best trials are re-run with tuning seeds 1001 and 1002** (each its own split); the winner has the best mean validation accuracy over its three seeds; then 10 final seeds (0–9) on the full training set and the 10 000 test images. Every arm tunes the same 3 hyperparameters.

### 2.3 Statistics
Welch two-sided, 95% CI, Cohen's d, Holm over the 2 confirmatory comparisons, TOST margin ±1.0 pp (as E000031, from the seed SD of about 0.3–0.5 pp at full size).

### 2.4 Reproduce
```bash
cd experiments/E000038-lowrank-plus-hadamard-head
uv sync --frozen && bash scripts/reproduce.sh
```
Downloads CIFAR-10 on first use.

### 2.5 Environment
Windows 11 26H2 (build 26300.10253); WSL2 2.4.11.0, kernel 5.15.167.4-microsoft-standard-WSL2; Ubuntu 24.04.1 LTS; NVIDIA driver 621.01; RTX 3060 12 GB; uv 0.14.0; Python 3.12 (managed); torch as in `uv.lock`. Not bit-deterministic. Seconds per run are indicative (parallel groups).

## 3. Results

Numbers from `scripts/analyze.py` (`results/summary.md`), following the pre-registered plan. The run was not interrupted; 0 of 50 final runs and 0 of 60 tuning trials diverged. Seconds per run are indicative only (three groups shared the GPU) and were not an outcome.

### 3.1 Test accuracy

| Arm | n | Test acc. mean ± std (%) | 95% CI | Train s / run | Diverged | Tuning: best val / median val (12 trials), diverged |
|---|---|---|---|---|---|---|
| dense | 10 | 89.67 ± 0.23 | [89.51, 89.83] | 137 | 0 | 88.98 / 87.83, 0 |
| wht | 10 | 87.95 ± 0.27 | [87.76, 88.15] | 145 | 0 | 87.90 / 85.78, 0 |
| lowrank | 10 | 84.63 ± 0.32 | [84.40, 84.86] | 151 | 0 | 84.32 / 83.01, 0 |
| wht_lr | 10 | 88.55 ± 0.12 | [88.46, 88.64] | 113 | 0 | 87.80 / 86.91, 0 |
| monarch | 10 | 89.41 ± 0.22 | [89.25, 89.57] | 226 | 0 | 89.08 / 86.11, 0 |

### 3.2 Confirmatory comparisons

Confirmatory: treatment minus baseline (accuracy points; Welch; Holm over 2; TOST margin ±1.0 pp)

| Comparison | Δ (pp) | 95% CI | Cohen's d | p (raw) | p (Holm) | p (TOST) | verdict |
|---|---|---|---|---|---|---|---|
| wht_lr_vs_wht | +0.60 | [+0.39, +0.80] | +2.85 | 0.0000 | 0.0000 | 0.0005 | equivalent |
| wht_lr_vs_lowrank | +3.92 | [+3.68, +4.16] | +16.15 | 0.0000 | 0.0000 | 1.0000 | difference |

**Reading by the pre-registered rule** (Holm-significant and |Δ| ≥ 1.0 pp: difference; TOST significant: equivalent; otherwise inconclusive): `wht_lr` − `lowrank` is a **difference** (+3.92 pp); `wht_lr` − `wht` is **equivalent** within ±1.0 pp (+0.60 pp; it is also Holm-significant, but smaller than the margin). H1 is supported through the first comparison. Against the expectation written before the run: `monarch` is the closest to dense (as expected); `wht_lr` > `wht` by about 1 pp was not met (+0.60 pp); and `wht_lr` and `lowrank` were expected within 1 pp of each other but are 3.92 pp apart.

### 3.3 Exploratory comparisons (uncorrected)

Exploratory comparisons (uncorrected)

| Comparison | Δ (pp) | 95% CI | Cohen's d | p (raw) | p (TOST) |
|---|---|---|---|---|---|
| wht_vs_dense | -1.72 | [-1.95, -1.48] | -6.90 | 0.0000 | 1.0000 |
| lowrank_vs_dense | -5.04 | [-5.30, -4.77] | -18.17 | 0.0000 | 1.0000 |
| wht_lr_vs_dense | -1.12 | [-1.29, -0.94] | -6.15 | 0.0000 | 0.9170 |
| monarch_vs_dense | -0.26 | [-0.47, -0.05] | -1.15 | 0.0193 | 0.0000 |
| lowrank_vs_wht | -3.32 | [-3.60, -3.04] | -11.22 | 0.0000 | 1.0000 |
| wht_lr_vs_monarch | -0.86 | [-1.03, -0.69] | -4.78 | 0.0000 | 0.0531 |

#### Exploratory and unexpected findings
- The rank-3 low-rank head is 5.04 pp below the dense head, much worse than the WHT head (-1.72 pp): at about 3 000 parameters the fixed WHT mixing is a far better prior than a rank-3 bottleneck, which explains most of the confirmatory difference.
- The Monarch head (8 448 parameters per layer) is within 0.26 pp of dense (TOST p < 0.0001, equivalent within 1 pp) but 0.86 pp better than `wht_lr` (p < 0.0001) at about 6 times the head parameters.
- The WHT-based heads have the smallest seed spread (SD 0.12 for `wht_lr`, 0.23 to 0.32 for the others), so small gaps are precisely measured.
- The best learning rates are 0.0057 (dense), 0.0064 (`wht_lr`), 0.0075 (`wht`), 0.0077 (`lowrank`) and 0.0087 (`monarch`), with the range's maximum at 0.01: the structured arms sit in the top 12% of the log range, so a wider range could move them.

### 3.4 Threats to validity (design, written before the runs)
- **What the seeds vary.** The 10 final seeds vary initialization and the order and augmentation of the mini-batches on the fixed 50 000 / 10 000 CIFAR-10 split of the training and test sets, so the intervals describe initialization and mini-batch variance only.
- **Tuning.** 12 trials per arm with independent draws, tuning as long as the final run, 3 tuning seeds for the best candidates, the same 3 hyperparameters per arm; a winner at an edge of a range is reported. A 12-trial random search is a noisy optimum, and structured layers may need learning rates outside the shared range (Qiu et al.).
- **Parameter matching.** The matched comparison uses 2 944 against 3 200 head parameters; `monarch` (8 448 per layer) and `dense` are not matched and are reported as references. Parameter count is not the same as compute: the WHT term is a fixed matmul here, and the low-rank and WHT terms have different costs.
- **Fixed settings.** The trunk, the head width (256), rank 1 for the added term and rank 3 for the low-rank arm, the schedule, 30 epochs and AdamW are fixed, not tuned; another rank would change the verdict.
- **Power.** A 1.0 pp margin against a seed SD of about 0.3–0.5 pp is detectable with 10 seeds; structured heads with unstable training have larger SD and the verdict then reads "inconclusive".
- **Multiple comparisons.** Holm over the 2 confirmatory comparisons; everything else is exploratory.
- **Pre-registration.** Plan committed and pushed before the first tuning run; hash in `experiment.yaml`.
- **Scope.** One dataset, one small trunk, two-layer heads of width 256; low-rank plus diagonal is a known family and no claim is made beyond this head setting.
- **Results-time caveats.** The matched comparison is against a rank-3 head, which is weak; a higher rank or a low-rank-plus-diagonal arm would give a different comparison, and the experiment does not separate what the WHT part and the rank-1 part each add. The structured arms' best learning rates are near the top of the range. The equivalence of `wht_lr` and `wht` is within ±1.0 pp, not exact: the +0.60 pp is statistically distinguishable from 0.

### 3.5 Findings registered
- **F-140 (positive):** at matched size the WHT + rank-1 head beats a rank-3 low-rank head by 3.92 pp (Holm p < 0.0001).
- **F-141 (null):** adding rank-1 to the WHT head gives +0.60 pp, equivalent within ±1.0 pp.
- **F-142 (mixed):** exploratory ordering against dense: Monarch -0.26 pp, WHT + rank-1 -1.12 pp, WHT -1.72 pp, low-rank -5.04 pp.

## 4. Paper draft

**Abstract.** Walsh-Hadamard (WHT) heads have about a thousand parameters per layer but trail a dense head by about 1 pp on CIFAR-10. We test whether adding a rank-1 term to the WHT layer (2 944 head parameters) closes the gap or beats a pure rank-3 low-rank head with 3 200 parameters, in a shared convolutional trunk trained for 30 epochs (10 seeds per arm, 12 independent tuning trials per arm). The WHT + rank-1 head beats the low-rank head by 3.92 pp (95% CI [+3.68, +4.16], Holm p < 0.0001) and is equivalent within 1 pp to the WHT-only head (+0.60 pp, TOST p = 0.0005); it stays 1.12 pp below the dense head, while a Monarch head with 8 448 parameters per layer is within 0.26 pp of it. The result is limited to one dataset and one trunk.

**Discussion.** The pre-registered expectation was that a rank-1 correction would add about 1 pp to a fixed Walsh-Hadamard head and that the sum would be close to a low-rank head of the same size. The first was not met (+0.60 pp, equivalent within the margin) and the second was far off: the WHT-based head is 3.9 pp better than the rank-3 head, so at about 3 000 parameters the fixed Hadamard mixing carries almost all the accuracy and the learned low-rank part adds little. The dense and Monarch heads, with 20 to 30 times and 3 times as many head parameters, remain ahead by 1.1 and 0.9 pp. Limits: one dataset, one trunk, a rank-3 baseline, 30 epochs, and learning rates near the top of the tuned range.

**Conclusion.** For heads of about 3 000 parameters on CIFAR-10, a fixed Walsh-Hadamard layer with a rank-1 term is much better than a rank-3 low-rank layer, and the rank-1 term itself adds less than 1 pp.

## 5. Relevance score

Both dates: 2026-12-25. Scored from scratch for this experiment against the rubric anchors (N: "combination not found in a documented literature search" = 3, built from two known families scored 2.5; E: anchor 3 is |d| ≥ 0.5 and p < 0.05 or equivalence shown, anchor 4 needs 2+ datasets; A: "gain only in a narrow toy setting" = 1; C: "active topic" = 3, a niche inside it scored 2.5). Hand computation: 0.25·2.5 + 0.25·3.5 + 0.15·3.0 + 0.10·1.25 + 0.15·1.0 + 0.10·2.5 = 0.625 + 0.875 + 0.450 + 0.125 + 0.150 + 0.250 = 2.475, rounded half-up to ERS = **2.48** (N 2.5, E 3.5, R 3.0, TRL 3 -> T 1.25, A 1.0, C 2.5).

| Criterion | Score | Justification |
|---|---|---|
| N novelty | 2.5 | Walsh-Hadamard layers replace 1x1 convolutions with a CIFAR-10 accuracy loss and no low-rank term (2104.07085) and low-rank plus sparse tensor compression is a known family (2111.01697), but the two 2026-12-25 searches (snippet-level) found no paper adding a low-rank term to a Walsh-Hadamard layer: a combination not found, built from two known families in a classifier head. |
| E evidence | 3.5 | 10 seeds per arm, independent 12-trial tuning per arm and 3 tuning seeds; the matched comparison is +3.92 pp (d 16.2, Holm p < 0.0001) and the other confirmatory comparison is shown equivalent (+0.60 pp, TOST p = 0.0005); scored 3.5 because both verdicts are clear-cut, but it holds for one dataset and one trunk. |
| R reproducibility | 3.0 | Pinned uv.lock, committed code, plan pushed before the first tuning run (commit a202a88); one-command script; CIFAR-10 downloads automatically; 7.2 h of summed run time (about 2.8 h wall) on one consumer GPU, three parallel groups; no clean-clone run and no third-party reproduction. |
| T readiness | TRL 3 (T = 1.25) | TRL 3: laboratory comparison on CIFAR-10 with a small CNN; no application. |
| A applicability | 1.0 | Practical gain: narrow; at about 3 000 head parameters the WHT + rank-1 head is 3.9 pp better than a low-rank head but 1.1 pp below a dense head, so it is a usable small head only where head size matters, not a general improvement. |
| C timeliness | 2.5 | Structured and low-rank layers, and efficient adapters, are an active topic (several 2025-2026 papers in the searches); Walsh-Hadamard heads are a niche inside it. |

Search queries: "low-rank plus diagonal structured matrix layer Walsh-Hadamard transform neural network compared to Monarch low-rank parameter-efficient"; "low-rank plus diagonal structured weight matrix sum of low-rank and sparse or Hadamard parameterization efficiency".

<!-- BEGIN:ers-validation (generated by tools/validate_ers.py) -->

### 5.1 ERS validation: WARN

`tools/validate_ers.py` run on 2026-12-25: recomputes the ERS, checks that each justification cites this experiment's own evidence, and compares the six sub-scores with the previous 5 experiments to detect carried-over scores.

| Experiment | N | E | R | TRL | T | A | C | ERS (conclusion) |
|---|---|---|---|---|---|---|---|---|
| E000028 | 2.5 | 3.5 | 2.5 | 3 | 1.25 | 1.5 | 4.0 | 2.63 |
| E000029 | 2.0 | 3.5 | 2.5 | 3 | 1.25 | 2.0 | 4.0 | 2.58 |
| E000030 | 1.5 | 4.0 | 3.0 | 3 | 1.25 | 1.0 | 3.0 | 2.40 |
| E000031 | 2.5 | 3.0 | 3.0 | 3 | 1.25 | 1.0 | 3.5 | 2.45 |
| E000033 | 2.0 | 3.5 | 3.0 | 3 | 1.25 | 1.0 | 4.0 | 2.50 |
| **E000038 (this)** | 2.5 | 3.5 | 3.0 | 3 | 1.25 | 1.0 | 2.5 | 2.48 |

- WARN: R: sentence identical to E000031: "no clean-clone run and no third-party reproduction...."  [+1 more previous experiments]

<!-- END:ers-validation -->

## 6. References
1. Fast Walsh-Hadamard Transform and Smooth-Thresholding Based Binary Layers in Deep Neural Networks (arXiv:2104.07085).
2. Low-Rank+Sparse Tensor Compression for Neural Networks (arXiv:2111.01697).
3. Qiu et al. Compute Better Spent: Replacing Dense Layers with Structured Matrices (arXiv:2406.06248).
4. E000013 and E000031 (this repository), parents.
