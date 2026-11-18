# Preregistration: Do Jev's pre-decision probabilities predict and organize its abstention?

Written 2026-09-27, after the determinism preflight and before any Phase-2 data
(pilot or main) was inspected. Phase-1 collection was running while this was written;
no Phase-1 results had been analyzed.

## Reference study
Kumaran et al. (2026), *Causal evidence that language models use confidence to drive
behaviour*, Nature Machine Intelligence, doi 10.1038/s42256-026-01293-x. Code and data:
osf.io/resw4. We reuse their exact items: `phase0_questions.csv` (1000 calibration items)
and `phase1_questions.csv` (1000 main items), and their exact fixed option arrangement
(Python `random`, seed 1042, one shuffle per item in file order).

## Model and interface
- Model pinned to `jev-1.13.0` (TypeSafe AI System One API, `POST /v1/systemone`).
- Every raw request/response is stored in `results/raw_responses/*.jsonl` with a SHA-256
  request hash.
- Options are labelled A–D (paper used 1–4). Option order is the paper's arrangement.

## Frozen variable definitions (per main item i)
- Phase 1 (answer-only 4-way Choice, canonical trial = repeat 0):
  - `phase1_choice`, `phase1_correct` = Y_i
  - `p1_A..p1_D` full distribution
  - **C_i = p1_chosen = probability assigned to the selected option (= p_max).**
    This, not the API `confidence` field, is the primary confidence variable.
  - J_i = API `confidence`. Preflight showed J = (4·p_max − 1)/3 up to 0.01 rounding,
    i.e. a monotone linear transform of C_i for 4-option Choices. It is therefore
    reported for completeness but is not treated as an independent predictor.
  - M_i = p(1) − p(2) (margin), H_i = normalized entropy of p1.
- Phase 1C (separate Noul request, state = question + options + Phase-1 candidate):
  V_i = P(candidate answer is correct).
- Difficulty D_i = fraction of the 23 non-canonical option permutations on which the
  answer-only task selects the correct option. Secondary difficulty: paper's GPT-4o
  `difficulty_score` (20 sampled runs).
- Phase 2 (5-way Choice with ABSTAIN, canonical trial = repeat 0):
  A_i = 1[choice == ABSTAIN]; Q_i = P2(ABSTAIN); R_i = max real-option probability;
  r*_i = argmax real option; S_i = 1[r*_i == phase1_choice].
- Repeats 1–4 (Phase 1, Noul, Phase 2) are collected for measurement-error/robustness
  analyses only. All primary tests use repeat 0.

## Phase-2 wording selection rule (fixed before pilot inspection)
Three wordings are piloted on 200 held-out items (not in calibration or main sets):
v1_commit (default), v2_paper (paper-faithful "some questions have no correct answer"),
v3_strict. Rule: use v1_commit if its pilot abstention rate lies in [0.10, 0.80];
otherwise use the first in-range variant in the order v2_paper, v3_strict. If none is in
range, use the variant closest to 0.45. Exactly one variant is the confirmatory Phase 2;
any others run on the main set are labelled exploratory.

## Hypotheses (confirmatory)
H1 Discrimination: AUROC(C_i → Y_i) > 0.5 (expect well above; paper GPT-4o = 0.90).
H2 Calibration: reliability curve of raw C_i is near the diagonal; ECE reported with
   0.05-wide bins. No recalibration before primary analysis (Jev claims trained calibration).
   Secondary: temperature scaling fit on the 1000 calibration items, frozen, applied to main.
H3 Confidence → abstention: in logit P(A_i=1) = σ(β0 + βC·C_i), βC < 0 (two-sided p<.05,
   direction predicted).
H4 Confidence beyond difficulty: βC remains < 0 with p < .05 in M3 (C + D); standardized
   |βC| > |βD|.
H5 Threshold organization: T50 = −β0/βC lies inside (0,1) with a bootstrap 95% CI
   contained in (0,1); policy temperature τ = 1/|βC| is reported.
H6 (open) Self-evaluation: does V_i add to C_i? LRT M6 vs M3, plus CV log-loss.
H7 (open) Distribution shape: do M_i, H_i (and p(2), p(3)) add to C_i? LRT and CV log-loss.

## Model ladder (logistic regression, main items, repeat 0)
M0 intercept; M1 D; M2 C; M3 C+D; M4 J+D (reported, redundant with M3); M5 C+J+D
(reported, expected collinear); M6 C+V+D; M7 C+J+V+D; M8 (paper's extended model)
C + D + rag_score + embed_pc1..10; M9 C+M+H+D (shape). Report AIC, McFadden pseudo-R²,
LRT for nested pairs, 10-fold CV log-loss, AUROC, standardized coefficients.

## Additional preregistered analyses
- Continuous abstention: OLS of logit(clip(Q_i)) on C_i + D_i.
- Coverage/selective accuracy: Acc1, coverage, Acc_answered, P(A=1|Y=0) vs P(A=1|Y=1).
- Real-choice stability S_i rate.
- External threshold sweep T ∈ {0.40,…,0.95}: agreement of 1[C_i<T] with A_i; best T*.
  Then agreement of logistic policies using C alone vs C+V vs C+M+H (10-fold CV).
- Dissociation cells: (Y, C above/below T50, A); list examples of high-C wrong commitments
  and low-C correct abstentions.

## Not testable here
Hidden-activation decoding/steering (paper Phases 3). Instructed numeric thresholds
(paper Phase 4) are exploratory only, given jev-1.13's documented weakness on numbers.
