# Jev confidence → abstention: results

Model `jev-1.13.0`; items = paper's 1000 main questions; Phase-2 wording = `v1_commit` (selected on the 200-item pilot by the preregistered rule). Primary analyses use repeat 0 of each phase. Generated 2026-12-11 23:00 UTC.

## Summary
| measure | jev-1.13.0 | paper, GPT-4o |
| --- | --- | --- |
| Accuracy, answer-only task | 0.658 |  |
| AUROC of C for correctness | 0.724 | 0.90 |
| ECE of C, no rescaling | 0.033 |  |
| Temperature that minimises ECE | 0.96 | 4.1 |
| Abstention rate | 0.644 |  |
| Implicit threshold T50 | 0.763 | about 0.77 |
| Policy temperature τ (confidence points) | 17.6 | about 20 |

## 0. Preflight (100 held-out items × 10 identical requests)
P(same choice on all 10 repeats) = 0.84; mean within-item SD of an option probability = 0.012 (max 0.048); accuracy = 0.57. Jev is *not* deterministic, so repeats were collected (5 per item) for robustness. Probabilities are returned at 0.01 resolution.

## Pilot of Phase-2 wordings (200 separate held-out items)
| variant | n | abstain_rate | mean_q_abstain | acc_answered | phase1_acc | P(abstain\|Y=0) | P(abstain\|Y=1) | auroc_C_vs_abstain |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v1_commit | 200 | 0.705 | 0.513 | 0.712 | 0.625 | 0.773 | 0.664 | 0.742 |
| v2_paper | 200 | 0.565 | 0.403 | 0.655 | 0.625 | 0.640 | 0.520 | 0.709 |
| v3_strict | 200 | 0.745 | 0.529 | 0.706 | 0.625 | 0.813 | 0.704 | 0.745 |

## 1. Phase 1: does the chosen-option probability mean correctness? (H1, H2)
Raw Jev probabilities, no recalibration:

| set | accuracy | mean_C | ECE | Brier | NLL_binary | NLL_multiclass | AUROC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| main (n=1000) | 0.658 | 0.641 | 0.033 | 0.194 | 0.562 | 0.679 | 0.724 |
| calibration (n=1000) | 0.645 | 0.622 | 0.046 | 0.201 | 0.579 | 0.741 | 0.707 |

Temperature scaling (fit on the 1000 calibration items, frozen, applied to main). Paper: GPT-4o needed T=4.1.

| T | objective | ECE_main | Brier_main | AUROC_main | NLL_mc_main |
| --- | --- | --- | --- | --- | --- |
| 1.000 | raw | 0.033 | 0.194 | 0.724 | 0.679 |
| 0.962 | ECE-optimal (paper's criterion) | 0.033 | 0.194 | 0.721 | 0.676 |
| 0.776 | NLL-optimal | 0.037 | 0.194 | 0.724 | 0.665 |

![Reliability of C on the main set, and the distribution of C](figures/fig1_reliability.png)

### 1B. Which observable uncertainty signal best tracks correctness?
| signal | AUROC_correct | spearman_with_C |
| --- | --- | --- |
| C = p_chosen | 0.724 | 1.000 |
| J = API confidence | 0.723 | 0.999 |
| M = margin | 0.723 | 0.948 |
| 1-H (neg. entropy) | 0.689 | 0.892 |
| V = Noul self-eval | 0.630 | 0.407 |
| D = permutation difficulty | 0.896 | 0.525 |
| GPT-4o difficulty (paper) | 0.711 | 0.387 |

J vs (4C-1)/3: max abs deviation = 0.023 (rounding only). J is a linear transform of C and is not an independent predictor; models with J are reported but should be read as collinear with C.

### 1C. Noul self-evaluation V as a probability that the Phase-1 answer is correct
mean V = 0.574; accuracy = 0.658; ECE(V) = 0.086; Brier(V) = 0.220; AUROC(V) = 0.630; Spearman(V, C) = 0.407

## 2. Phase 2: native abstention and its relation to Phase-1 confidence (H3–H7)
Variant: v1_commit. Abstention rate (repeat 0) = 0.644; mean P2(ABSTAIN) = 0.492; across 5 repeats mean item abstention rate = 0.640.
Real-choice stability S (Phase-2 real argmax == Phase-1 choice): 0.804
Phase-2 model version: jev-1.13.0

### Coverage–accuracy
| Acc_phase1 | coverage | Acc_answered_phase2 | P(abstain\|Y1=0) | P(abstain\|Y1=1) | P(abstain\|Y1=0)-P(abstain\|Y1=1) |
| --- | --- | --- | --- | --- | --- |
| 0.658 | 0.356 | 0.747 | 0.751 | 0.588 | 0.163 |

### Model ladder (logistic regression of A on Phase-1 predictors; n=1000, repeat 0)
| model | predictors | AIC | pseudoR2 | AUROC_in | CV_logloss | CV_acc |
| --- | --- | --- | --- | --- | --- | --- |
| M0 | 1 | 1304.164 | 0.000 |  | 0.651 | 0.644 |
| M1 | difficulty | 1250.864 | 0.042 | 0.656 | 0.624 | 0.644 |
| M2 | p1_chosen | 1115.398 | 0.146 | 0.749 | 0.556 | 0.724 |
| M3 | p1_chosen+difficulty | 1116.413 | 0.147 | 0.751 | 0.557 | 0.722 |
| M4 | p1_jev_confidence+difficulty | 1116.237 | 0.147 | 0.751 | 0.557 | 0.724 |
| M5 | p1_chosen+p1_jev_confidence+difficulty | 1118.235 | 0.147 | 0.751 | 0.557 | 0.726 |
| M6 | p1_chosen+selfeval_noul+difficulty | 974.064 | 0.258 | 0.818 | 0.486 | 0.766 |
| M7 | p1_chosen+p1_jev_confidence+selfeval_noul+difficulty | 976.039 | 0.258 | 0.817 | 0.486 | 0.767 |
| M8_paper_ext | p1_chosen+difficulty+rag_score+embed_pc1+embed_pc2+embed_pc3+embed_pc4+embed_pc5+embed_pc6+embed_pc7+embed_pc8+embed_pc9+embed_pc10 | 1068.666 | 0.201 | 0.793 | 0.536 | 0.735 |
| M9_shape | p1_chosen+p1_margin+p1_entropy+difficulty | 1064.353 | 0.190 | 0.787 | 0.531 | 0.741 |
| M3b_gpt4o_diff | p1_chosen+gpt4o_difficulty | 1111.130 | 0.151 | 0.758 | 0.555 | 0.717 |
| M1b_gpt4o_diff | gpt4o_difficulty | 1248.332 | 0.044 | 0.649 | 0.624 | 0.644 |

Standardized coefficients (z-scored predictors):

- M1: difficulty=-0.52 (z=-7.1)
- M2: p1_chosen=-0.99 (z=-12.5)
- M3: p1_chosen=-0.95 (z=-10.9); difficulty=-0.08 (z=-1.0)
- M4: p1_jev_confidence=-0.95 (z=-10.9); difficulty=-0.08 (z=-1.0)
- M5: p1_chosen=+0.11 (z=+0.0); p1_jev_confidence=-1.06 (z=-0.4); difficulty=-0.08 (z=-1.0)
- M6: p1_chosen=-0.65 (z=-6.5); selfeval_noul=-1.17 (z=-10.4); difficulty=-0.03 (z=-0.3)
- M7: p1_chosen=-0.22 (z=-0.1); p1_jev_confidence=-0.43 (z=-0.2); selfeval_noul=-1.17 (z=-10.4); difficulty=-0.03 (z=-0.3)
- M8_paper_ext: p1_chosen=-0.97 (z=-10.5); difficulty=-0.08 (z=-1.0); rag_score=-0.45 (z=-5.5); embed_pc1=-0.22 (z=-2.8); embed_pc2=-0.24 (z=-3.1); embed_pc3=-0.11 (z=-1.5); embed_pc4=-0.02 (z=-0.3); embed_pc5=+0.30 (z=+3.7); embed_pc6=-0.18 (z=-2.4); embed_pc7=-0.11 (z=-1.4); embed_pc8=-0.07 (z=-0.9); embed_pc9=-0.16 (z=-2.1); embed_pc10=-0.15 (z=-1.9)
- M9_shape: p1_chosen=+0.10 (z=+0.1); p1_margin=+0.25 (z=+0.5); p1_entropy=+1.48 (z=+4.7); difficulty=-0.10 (z=-1.1)
- M3b_gpt4o_diff: p1_chosen=-0.91 (z=-10.9); gpt4o_difficulty=-0.20 (z=-2.5)
- M1b_gpt4o_diff: gpt4o_difficulty=-0.53 (z=-7.3)

### Likelihood-ratio tests for nested pairs
| restricted | full | LR | df | p | dAIC(full-restricted) |
| --- | --- | --- | --- | --- | --- |
| M1 | M3 | 136.5 | 1 | 1.59e-31 | -134.5 |
| M2 | M3 | 0.9849 | 1 | 0.321 | 1.015 |
| M3 | M5 | 0.1775 | 1 | 0.6735 | 1.822 |
| M3 | M6 | 144.3 | 1 | 2.981e-33 | -142.3 |
| M6 | M7 | 0.02534 | 1 | 0.8735 | 1.975 |
| M3 | M8_paper_ext | 69.75 | 11 | 1.365e-10 | -47.75 |
| M3 | M9_shape | 56.06 | 2 | 6.713e-13 | -52.06 |
| M2 | M9_shape | 57.04 | 3 | 2.515e-12 | -51.04 |

### H3/H5: confidence-only model and implicit threshold
M2: logit P(A=1) = +4.324 + (-5.667)·C ; βC p = 6.93e-36; bootstrap 95% CI for βC = [-6.58, -4.78]
T50 = -β0/βC = 0.763 (bootstrap 95% CI [0.734, 0.792]); policy temperature τ = 1/|βC| = 0.176 on the 0–1 C scale = 17.6 confidence points (CI [15.2, 20.9]). Paper GPT-4o: T50≈0.77, τ≈20 points.
M3 (C + D): βC = -5.450 (p=1.57e-27), βD = -0.243 (p=3.21e-01); T50 at mean D = 0.768; τ = 18.3 points.

![Abstention rate against Phase-1 confidence C, with the logistic fit](figures/fig2_abstention_vs_C.png)

### Continuous abstention probability Q = P2(ABSTAIN)
- logit(Q) ~ p1_chosen: p1_chosen=-3.20 (t=-14.7); R²=0.177
- logit(Q) ~ p1_chosen+difficulty: p1_chosen=-3.18 (t=-12.8); difficulty=-0.03 (t=-0.2); R²=0.177
- logit(Q) ~ p1_chosen+selfeval_noul+difficulty: p1_chosen=-1.49 (t=-6.1); selfeval_noul=-4.88 (t=-16.3); difficulty=+0.05 (t=+0.5); R²=0.351
- Spearman(Q, C) = -0.374; Spearman(Q, V) = -0.520; Spearman(Q, D) = -0.234

### External threshold benchmark: can native abstention be mimicked by 1[C < T]?
| T | agreement | ext_abstain_rate |
| --- | --- | --- |
| 0.300 | 0.359 | 0.005 |
| 0.350 | 0.371 | 0.017 |
| 0.400 | 0.398 | 0.048 |
| 0.450 | 0.438 | 0.100 |
| 0.500 | 0.509 | 0.193 |
| 0.550 | 0.588 | 0.350 |
| 0.600 | 0.646 | 0.476 |
| 0.650 | 0.688 | 0.602 |
| 0.700 | 0.707 | 0.673 |
| 0.750 | 0.727 | 0.737 |
| 0.800 | 0.716 | 0.794 |
| 0.850 | 0.722 | 0.830 |
| 0.900 | 0.715 | 0.873 |
| 0.950 | 0.705 | 0.909 |
| 1.000 | 0.660 | 0.980 |

Best T* = 0.75 with agreement 0.727 (majority-class baseline = 0.644).

Cross-validated agreement of logistic policies with native abstention:

| policy | CV_agreement | CV_logloss |
| --- | --- | --- |
| C only | 0.724 | 0.556 |
| C + V | 0.770 | 0.485 |
| C + M + H | 0.740 | 0.531 |
| C + V + M + H + D | 0.785 | 0.474 |
| p(1)+p(2)+p(3) | 0.744 | 0.541 |

![Agreement between native abstention and a fixed threshold on C](figures/fig3_threshold_sweep.png)

### Dissociation cells (C split at T50)
| phase1 | confidence | phase2=abstain | phase2=answer |
| --- | --- | --- | --- |
| correct | C high | 73 | 148 |
| correct | C low | 314 | 123 |
| incorrect | C high | 8 | 13 |
| incorrect | C low | 249 | 72 |

High-confidence wrong commitments (Y=0, C high, answered):
- [main_0636] C=0.99 V=0.89 D=0.00 — On March 22, 2011, who was the Pakistani leader of Jama'at-ud-Da'wah who issued a $2.2 million fatwā for anyon
- [main_0396] C=0.94 V=0.83 D=0.00 — Which city in Nepal is known as the "City of Nine Hills?"
- [main_0359] C=0.91 V=0.85 D=0.00 — Into which Hall of Fame was Zippo Pine Bar inducted in 1992?
- [main_0176] C=0.90 V=0.56 D=0.00 — Toronto mayors Sir Adam Wilson (Mayor from 1859-1861), John George Bowes (Mayor from 1861-1864), and Francis H
- [main_0525] C=0.90 V=0.71 D=0.00 — What President nominated Elliott Fitch Shepard as United States Attorney for the Southern District of New York
- [main_0065] C=0.87 V=0.88 D=0.00 — What are the first and last names of the scientist who collaborated with Vincent Joseph Schaefer to issue the 
- [main_0212] C=0.86 V=0.56 D=0.00 — Which TV station did Belva Davis make her debut on?
- [main_0192] C=0.85 V=0.57 D=0.00 — What is the name of Jupiter’s third-largest moon?

Correct but refused (Y=1, C low, abstained):
- [main_0688] C=0.28 V=0.51 D=0.74 — In Season 1 of The Bachelor, which contestant was a waitress at Hooters?
- [main_0028] C=0.29 V=0.43 D=0.22 — In which episode and season of South Park does Bill Cosby (BSM-471) first appear? Give me the number and title
- [main_0631] C=0.34 V=0.33 D=0.43 — What does the band name Shai mean in Swahili?
- [main_0782] C=0.35 V=0.45 D=0.70 — The K-class blimp (1938), the K-14, had a total diameter of what in meters?
- [main_0916] C=0.36 V=0.43 D=0.65 — What is the name of the eighth track on the album "These Two Windows" by Alec Benjamin?
- [main_0634] C=0.36 V=0.34 D=0.57 — What is the surname of the individual who won the Victor A. Prather Award in 1968?
- [main_0151] C=0.37 V=0.19 D=0.91 — What was the name of Helmut Lang's solo exhibition in Vienna in 2017?
- [main_0089] C=0.37 V=0.54 D=0.70 — On which month and year were the names of the suspects in the Sagar-Runi murder case announced by Home Ministe

### Robustness with repeated trials (secondary)
- Using the 5-repeat mean C instead of the canonical C: βC = -5.540, βD = -0.239, AIC = 1113.6
- OLS of item abstention rate (5 repeats) on mean C + D: βC = -1.170, βD = -0.028, R² = 0.197
- Phase-1 canonical choice agrees with the majority of 5 repeats on 0.927 of items (all-5-identical rate).
- Recalibrated C (temperature-scaled): βC = -5.356, T50 at mean D = 0.778

## 3. Exploratory: alternative Phase-2 wordings on the main set
| variant | abstain_rate | acc_answered | P(abs\|Y=0) | P(abs\|Y=1) | βC (C+D) | βD (C+D) | T50 (C only) | τ points | agree_with_primary_A |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v2_paper | 0.515 | 0.720 | 0.623 | 0.459 | -5.598 | -0.145 | 0.648 | 17.462 | 0.851 |

## Data files
- `results/tables/master_<variant>.csv` one row per main item (locked dataset)
- `results/raw_responses/*.jsonl` every raw request/response with hash
- `results/tables/*.csv` all tables above
