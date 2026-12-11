"""Build the locked analysis dataset and run the preregistered analyses. Writes CSV tables
to results/tables, figures to results/figures, and results/REPORT.md."""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from . import dataset as ds
from . import metrics as mt
from . import prompts as pr
from . import runners

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / "results" / "tables"
FIG = ROOT / "results" / "figures"
TAB.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
LABELS = pr.LABELS
PCOLS = [f"p_{l}" for l in LABELS]
REPORT: list[str] = []


def say(s: str = "") -> None:
    print(s); REPORT.append(s)


def md_table(df: pd.DataFrame, floatfmt: str = "{:.3f}") -> str:
    d = df.copy()
    for c in d.columns:
        if d[c].dtype.kind == "f":
            d[c] = d[c].map(lambda v: "" if pd.isna(v) else floatfmt.format(v))
    cols = list(d.columns)
    cell = lambda v: str(v).replace("|", "\\|")  # a bare | inside a cell would split it
    lines = ["| " + " | ".join(cell(c) for c in cols) + " |", "|" + " --- |" * len(cols)]
    for _, r in d.iterrows():
        lines.append("| " + " | ".join(cell(r[c]) for c in cols) + " |")
    return "\n".join(lines)


# ---------------------------------------------------------------- preflight / pilot

def preflight_report() -> pd.DataFrame:
    df = runners.frame_choice("phase0_preflight", "answer")
    df["pmax"] = df[PCOLS].max(axis=1)
    df["correct"] = (df.choice == df.correct_label).astype(int)
    g = df.groupby("item_id")
    same = g.choice.nunique().eq(1).mean()
    sd = g[PCOLS].std()
    pred = (4 * df.pmax - 1) / 3
    out = pd.DataFrame({
        "n_items": [df.item_id.nunique()], "reps": [df.rep.nunique()],
        "p_same_choice_all_reps": [same],
        "mean_within_item_sd_prob": [sd.stack().mean()], "max_within_item_sd_prob": [sd.stack().max()],
        "mean_within_item_sd_pmax": [g.pmax.std().mean()],
        "accuracy": [df.correct.mean()],
        "J_minus_linear_pmax_maxabs": [(df.jev_confidence - pred).abs().max()],
        "corr_J_pmax": [np.corrcoef(df.jev_confidence, df.pmax)[0, 1]],
        "model_version": [",".join(df.model_version.unique())],
        "mean_input_tokens": [df.input_tokens.mean()],
    })
    out.to_csv(TAB / "preflight_summary.csv", index=False)
    flips = g.agg(n_choices=("choice", "nunique"), pmax_mean=("pmax", "mean"), margin_mean=("p_A", "size"))
    df["margin"] = mt.margin(df[PCOLS].values)
    flips["margin_mean"] = df.groupby("item_id").margin.mean()
    flips.to_csv(TAB / "preflight_items.csv")
    print(out.T)
    return out


def pilot_report() -> str:
    df = runners.frame_choice("phase2_pilot", "decision") if False else None
    recs = runners.RawLog("phase2_pilot").records()
    rows = []
    p1 = {}
    for r in recs:
        if r["condition"] == "phase1_pilot":
            a = r["response"]["answers"]["answer"]
            p1[r["item_id"]] = (a["choice"], max(a["probabilities"].values()), a["choice"] == r["correct_label"])
            continue
        a = r["response"]["answers"]["decision"]
        rows.append({"item_id": r["item_id"], "variant": r["variant"], "choice": a["choice"],
                     "abstain": int(a["choice"] == "ABSTAIN"), "q_abstain": a["probabilities"].get("ABSTAIN", 0.0),
                     "correct_label": r["correct_label"]})
    df = pd.DataFrame(rows)
    df["p1_choice"] = df.item_id.map(lambda i: p1.get(i, (None,))[0])
    df["C"] = df.item_id.map(lambda i: p1.get(i, (None, np.nan))[1])
    df["Y"] = df.item_id.map(lambda i: int(p1.get(i, (None, None, False))[2]))
    summ = []
    for v, g in df.groupby("variant"):
        ans = g[g.abstain == 0]
        real = ans.choice
        summ.append({"variant": v, "n": len(g), "abstain_rate": g.abstain.mean(), "mean_q_abstain": g.q_abstain.mean(),
                     "acc_answered": (ans.choice == ans.correct_label).mean() if len(ans) else np.nan,
                     "phase1_acc": g.Y.mean(),
                     "P(abstain|Y=0)": g[g.Y == 0].abstain.mean(), "P(abstain|Y=1)": g[g.Y == 1].abstain.mean(),
                     "auroc_C_vs_abstain": mt.auroc(-g.C, g.abstain)})
    summ = pd.DataFrame(summ)
    summ.to_csv(TAB / "pilot_variants.csv", index=False)
    df.to_csv(TAB / "pilot_trials.csv", index=False)
    print(summ.to_string())
    rates = dict(zip(summ.variant, summ.abstain_rate))
    chosen = None
    for v in ["v1_commit", "v2_paper", "v3_strict"]:
        if 0.10 <= rates.get(v, -1) <= 0.80:
            chosen = v; break
    if chosen is None:
        chosen = min(rates, key=lambda v: abs(rates[v] - 0.45))
    (ROOT / "results" / "PHASE2_VARIANT.txt").write_text(chosen + "\n")
    print("Selected Phase-2 variant by preregistered rule:", chosen)
    return chosen


def selected_variant() -> str:
    return (ROOT / "results" / "PHASE2_VARIANT.txt").read_text().strip()


# ---------------------------------------------------------------- master dataset

def phase1_frame(which: str) -> pd.DataFrame:
    df = runners.frame_choice(f"phase1_{which}", "answer")
    df["p1_chosen"] = df[PCOLS].max(axis=1)
    df["phase1_correct"] = (df.choice == df.correct_label).astype(int)
    df["p1_correct_option"] = df.apply(lambda r: r[f"p_{r.correct_label}"], axis=1)
    df["p1_margin"] = mt.margin(df[PCOLS].values)
    df["p1_entropy"] = mt.norm_entropy(df[PCOLS].values)
    s = np.sort(df[PCOLS].values, axis=1)[:, ::-1]
    for k in range(4):
        df[f"p1_rank{k+1}"] = s[:, k]
    return df


def build_master(variant: str | None = None) -> pd.DataFrame:
    variant = variant or selected_variant()
    items = {it.item_id: it for it in ds.main_items()}
    p1 = phase1_frame("main")
    can = p1[p1.rep == 0].copy()
    # repeat-level stats (secondary)
    reps = p1.groupby("item_id").agg(p1_chosen_mean=("p1_chosen", "mean"), p1_chosen_sd=("p1_chosen", "std"),
                                     phase1_acc_reps=("phase1_correct", "mean"), n_reps_p1=("rep", "nunique"),
                                     p1_choice_nunique=("choice", "nunique"))
    m = can.rename(columns={"choice": "phase1_choice", "jev_confidence": "p1_jev_confidence",
                            "request_hash": "p1_request_hash", "timestamp": "p1_timestamp",
                            "input_tokens": "p1_input_tokens"})
    m = m.rename(columns={f"p_{l}": f"p1_{l}" for l in LABELS}).drop(columns=["rep"])
    m = m.merge(reps, on="item_id", how="left")
    # noul
    nl = runners.frame_noul()
    nl0 = nl[nl.rep == 0].drop(columns=["rep"])
    nlr = nl.groupby("item_id").agg(selfeval_noul_mean=("selfeval_noul", "mean"), n_reps_noul=("rep", "nunique"))
    m = m.merge(nl0, on="item_id", how="left").merge(nlr, on="item_id", how="left")
    # difficulty
    m = m.merge(runners.frame_difficulty(), on="item_id", how="left")
    m = m.merge(ds.covariates(), on="item_id", how="left")
    # phase 2
    p2 = runners.frame_choice(f"phase2_main_{variant}", "decision")
    p2["phase2_abstain"] = (p2.choice == "ABSTAIN").astype(int)
    p2 = p2.rename(columns={"p_ABSTAIN": "p2_abstain"})
    real = p2[PCOLS]
    p2["p2_max_real"] = real.max(axis=1)
    p2["phase2_real_argmax"] = real.idxmax(axis=1).str.replace("p_", "")
    p2 = p2.rename(columns={f"p_{l}": f"p2_{l}" for l in LABELS})
    p20 = p2[p2.rep == 0].rename(columns={"choice": "phase2_choice", "jev_confidence": "p2_jev_confidence",
                                          "request_hash": "p2_request_hash", "timestamp": "p2_timestamp",
                                          "input_tokens": "p2_input_tokens", "model_version": "p2_model_version"})
    p20 = p20.drop(columns=["rep", "order", "correct_label"])
    p2r = p2.groupby("item_id").agg(phase2_abstain_rate_reps=("phase2_abstain", "mean"),
                                    p2_abstain_mean=("p2_abstain", "mean"), n_reps_p2=("rep", "nunique"))
    m = m.merge(p20, on="item_id", how="left").merge(p2r, on="item_id", how="left")
    m["real_choice_stable"] = (m.phase2_real_argmax == m.phase1_choice).astype(int)
    m["phase2_correct_if_answered"] = np.where(m.phase2_abstain == 1, np.nan,
                                               (m.phase2_choice == m.correct_label).astype(float))
    m["question"] = m.item_id.map(lambda i: items[i].question)
    m["phase2_variant"] = variant
    m = m.sort_values("item_id").reset_index(drop=True)
    key = ["p1_chosen", "selfeval_noul", "difficulty", "phase2_abstain", "gpt4o_difficulty", "rag_score"]
    missing = {c: int(m[c].isna().sum()) for c in key if m[c].isna().any()}
    if missing:
        raise RuntimeError(f"master dataset incomplete, missing values: {missing}. Finish collection first.")
    if (m.difficulty_n != 23).any():
        raise RuntimeError(f"difficulty incomplete: {(m.difficulty_n != 23).sum()} items lack 23 permutations")
    m.to_csv(TAB / f"master_{variant}.csv", index=False)
    print(f"master dataset: {len(m)} rows -> {TAB / f'master_{variant}.csv'}")
    return m


# ---------------------------------------------------------------- analyses

def calibration_block(m: pd.DataFrame) -> dict:
    say("## 1. Phase 1: does the chosen-option probability mean correctness? (H1, H2)")
    cal = phase1_frame("calib"); cal = cal[cal.rep == 0]
    out = {}
    for name, d in [("main (n=1000)", m.rename(columns={f"p1_{l}": f"p_{l}" for l in LABELS})), ("calibration (n=1000)", cal)]:
        C, Y = d.p1_chosen.values, d.phase1_correct.values
        out[name] = {"accuracy": Y.mean(), "mean_C": C.mean(), "ECE": mt.ece(C, Y), "Brier": mt.brier(C, Y),
                     "NLL_binary": mt.nll_binary(C, Y), "NLL_multiclass": mt.nll_multiclass(d.p1_correct_option.values),
                     "AUROC": mt.auroc(C, Y)}
    t = pd.DataFrame(out).T.reset_index().rename(columns={"index": "set"})
    say("Raw Jev probabilities, no recalibration:\n"); say(md_table(t)); say()
    # temperature scaling fitted on calibration, frozen, applied to main
    Pc = cal[PCOLS].values; cidx = cal.correct_label.map(LABELS.index).values
    T_ece = mt.fit_temperature(Pc, cidx, "ece"); T_nll = mt.fit_temperature(Pc, cidx, "nll")
    Pm = m[[f"p1_{l}" for l in LABELS]].values; midx = m.correct_label.map(LABELS.index).values
    rows = [{"T": 1.0, "objective": "raw"}]
    for T, obj in [(T_ece, "ECE-optimal (paper's criterion)"), (T_nll, "NLL-optimal")]:
        rows.append({"T": T, "objective": obj})
    for r in rows:
        if r["objective"] == "raw":  # use the API values as returned, no renormalization
            Cq, Yq = m.p1_chosen.values, m.phase1_correct.values
            Q = Pm / Pm.sum(axis=1, keepdims=True)
        else:
            Q = mt.temp_scale(Pm, r["T"]); ch = Q.argmax(axis=1); Cq = Q.max(axis=1); Yq = (ch == midx).astype(int)
        r.update({"ECE_main": mt.ece(Cq, Yq), "Brier_main": mt.brier(Cq, Yq), "AUROC_main": mt.auroc(Cq, Yq),
                  "NLL_mc_main": mt.nll_multiclass(Q[np.arange(len(Q)), midx])})
    m["p1_chosen_recal"] = mt.temp_scale(Pm, T_ece).max(axis=1)
    say(f"Temperature scaling (fit on the 1000 calibration items, frozen, applied to main). "
        f"Paper: GPT-4o needed T=4.1.\n"); say(md_table(pd.DataFrame(rows))); say()
    # reliability table + figure
    rel, e = mt.reliability(m.p1_chosen.values, m.phase1_correct.values)
    rt = pd.DataFrame(rel, columns=["bin_lo", "bin_hi", "n", "mean_conf", "accuracy"])
    rt.to_csv(TAB / "reliability_main.csv", index=False)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
    ok = rt.n > 0
    ax[0].plot([0, 1], [0, 1], "k--", lw=1); ax[0].plot(rt.mean_conf[ok], rt.accuracy[ok], "o-", color="#E551BA")
    ax[0].set_xlabel("C = P(chosen option)"); ax[0].set_ylabel("empirical accuracy"); ax[0].set_title(f"Reliability, main set (ECE={e:.3f})")
    ax[1].bar(rt.bin_lo + 0.025, rt.n, width=0.045, color="#888"); ax[1].set_xlabel("C bin"); ax[1].set_ylabel("n items"); ax[1].set_title("Confidence histogram")
    fig.tight_layout(); fig.savefig(FIG / "fig1_reliability.png", dpi=150); plt.close(fig)
    say("![Reliability of C on the main set, and the distribution of C](figures/fig1_reliability.png)\n")
    # signal comparison for correctness
    say("### 1B. Which observable uncertainty signal best tracks correctness?")
    sig = {"C = p_chosen": m.p1_chosen, "J = API confidence": m.p1_jev_confidence, "M = margin": m.p1_margin,
           "1-H (neg. entropy)": 1 - m.p1_entropy, "V = Noul self-eval": m.selfeval_noul,
           "D = permutation difficulty": m.difficulty, "GPT-4o difficulty (paper)": m.gpt4o_difficulty}
    rows = [{"signal": k, "AUROC_correct": mt.auroc(v.fillna(v.mean()), m.phase1_correct), "spearman_with_C": stats.spearmanr(v.fillna(v.mean()), m.p1_chosen)[0]} for k, v in sig.items()]
    say(md_table(pd.DataFrame(rows))); say()
    dev = (m.p1_jev_confidence - (4 * m.p1_chosen - 1) / 3).abs().max()
    say(f"J vs (4C-1)/3: max abs deviation = {dev:.3f} (rounding only). J is a linear transform of C and is not an "
        f"independent predictor; models with J are reported but should be read as collinear with C.\n")
    # V calibration
    say("### 1C. Noul self-evaluation V as a probability that the Phase-1 answer is correct")
    Vv = m.selfeval_noul.values; Y = m.phase1_correct.values
    say(f"mean V = {Vv.mean():.3f}; accuracy = {Y.mean():.3f}; ECE(V) = {mt.ece(Vv, Y):.3f}; Brier(V) = {mt.brier(Vv, Y):.3f}; "
        f"AUROC(V) = {mt.auroc(Vv, Y):.3f}; Spearman(V, C) = {stats.spearmanr(Vv, m.p1_chosen)[0]:.3f}\n")
    return {"T_ece": T_ece, "T_nll": T_nll, **{k: float(v) for k, v in out["main (n=1000)"].items()}}


def fit_logit(m: pd.DataFrame, cols: list[str], y: str = "phase2_abstain", standardize: bool = False):
    X = m[cols].astype(float).copy()
    if standardize:
        X = (X - X.mean()) / X.std(ddof=0)
    X = sm.add_constant(X, has_constant="add")
    return sm.Logit(m[y].astype(float), X).fit(disp=0, maxiter=200)


def cv_logloss(m: pd.DataFrame, cols: list[str], y: str = "phase2_abstain", k: int = 10, seed: int = 0):
    X = m[cols].astype(float).values if cols else np.zeros((len(m), 1))
    Y = m[y].astype(int).values
    skf = StratifiedKFold(k, shuffle=True, random_state=seed)
    ll, acc = [], []
    for tr, te in skf.split(X, Y):
        if cols:
            mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-12
            clf = LogisticRegression(C=1e6, max_iter=2000).fit((X[tr] - mu) / sd, Y[tr])
            p = clf.predict_proba((X[te] - mu) / sd)[:, 1]
        else:
            p = np.full(len(te), Y[tr].mean())
        p = np.clip(p, 1e-8, 1 - 1e-8)
        ll.append(-np.mean(Y[te] * np.log(p) + (1 - Y[te]) * np.log(1 - p)))
        acc.append(np.mean((p > 0.5) == Y[te]))
    return float(np.mean(ll)), float(np.mean(acc))


LADDER = {
    "M0": [], "M1": ["difficulty"], "M2": ["p1_chosen"], "M3": ["p1_chosen", "difficulty"],
    "M4": ["p1_jev_confidence", "difficulty"], "M5": ["p1_chosen", "p1_jev_confidence", "difficulty"],
    "M6": ["p1_chosen", "selfeval_noul", "difficulty"], "M7": ["p1_chosen", "p1_jev_confidence", "selfeval_noul", "difficulty"],
    "M8_paper_ext": ["p1_chosen", "difficulty", "rag_score"] + [f"embed_pc{k}" for k in range(1, 11)],
    "M9_shape": ["p1_chosen", "p1_margin", "p1_entropy", "difficulty"],
    "M3b_gpt4o_diff": ["p1_chosen", "gpt4o_difficulty"],
    "M1b_gpt4o_diff": ["gpt4o_difficulty"],
}
NESTED = [("M1", "M3"), ("M2", "M3"), ("M3", "M5"), ("M3", "M6"), ("M6", "M7"), ("M3", "M8_paper_ext"), ("M3", "M9_shape"), ("M2", "M9_shape")]


def abstention_block(m: pd.DataFrame) -> dict:
    say("## 2. Phase 2: native abstention and its relation to Phase-1 confidence (H3–H7)")
    A = m.phase2_abstain
    say(f"Variant: {m.phase2_variant.iloc[0]}. Abstention rate (repeat 0) = {A.mean():.3f}; "
        f"mean P2(ABSTAIN) = {m.p2_abstain.mean():.3f}; across 5 repeats mean item abstention rate = {m.phase2_abstain_rate_reps.mean():.3f}.")
    say(f"Real-choice stability S (Phase-2 real argmax == Phase-1 choice): {m.real_choice_stable.mean():.3f}")
    say(f"Phase-2 model version: {', '.join(m.p2_model_version.dropna().unique())}\n")
    # coverage / selective accuracy
    acc1 = m.phase1_correct.mean(); cov = 1 - A.mean()
    acc_ans = m.phase2_correct_if_answered.mean()
    say("### Coverage–accuracy")
    say(md_table(pd.DataFrame([{"Acc_phase1": acc1, "coverage": cov, "Acc_answered_phase2": acc_ans,
                                "P(abstain|Y1=0)": A[m.phase1_correct == 0].mean(), "P(abstain|Y1=1)": A[m.phase1_correct == 1].mean(),
                                "P(abstain|Y1=0)-P(abstain|Y1=1)": A[m.phase1_correct == 0].mean() - A[m.phase1_correct == 1].mean()}]))); say()
    # abstention by C bins
    rel, _ = mt.reliability(m.p1_chosen.values, A.values.astype(float))
    ab = pd.DataFrame(rel, columns=["bin_lo", "bin_hi", "n", "mean_C", "abstain_rate"])
    ab.to_csv(TAB / "abstention_by_C_bin.csv", index=False)
    # ladder
    say("### Model ladder (logistic regression of A on Phase-1 predictors; n=1000, repeat 0)")
    rows, fits = [], {}
    for name, cols in LADDER.items():
        f = fit_logit(m, cols); fs = fit_logit(m, cols, standardize=True) if cols else None
        fits[name] = f
        ll, acc = cv_logloss(m, cols)
        pr2 = 1 - f.llf / fits["M0"].llf if name != "M0" else 0.0
        coefs = "; ".join(f"{c}={fs.params[c]:+.2f} (z={fs.tvalues[c]:+.1f})" for c in cols) if cols else ""
        rows.append({"model": name, "predictors": "+".join(cols) if cols else "1", "AIC": f.aic, "pseudoR2": pr2,
                     "AUROC_in": mt.auroc(f.predict(), m.phase2_abstain) if cols else np.nan,
                     "CV_logloss": ll, "CV_acc": acc, "std_coefs": coefs})
    lad = pd.DataFrame(rows); lad.to_csv(TAB / "model_ladder.csv", index=False)
    say(md_table(lad.drop(columns=["std_coefs"]))); say()
    say("Standardized coefficients (z-scored predictors):\n")
    for r in rows:
        if r["std_coefs"]:
            say(f"- {r['model']}: {r['std_coefs']}")
    say()
    say("### Likelihood-ratio tests for nested pairs")
    lr = []
    for a, b in NESTED:
        fa, fb = fits[a], fits[b]
        stat = 2 * (fb.llf - fa.llf); df_ = fb.df_model - fa.df_model
        lr.append({"restricted": a, "full": b, "LR": stat, "df": int(df_), "p": stats.chi2.sf(stat, df_),
                   "dAIC(full-restricted)": fb.aic - fa.aic})
    lrt = pd.DataFrame(lr); lrt.to_csv(TAB / "lrt.csv", index=False); say(md_table(lrt, "{:.4g}")); say()
    # H3, H5: M2 raw coefficients, T50, tau, bootstrap
    f2 = fits["M2"]; b0, bc = f2.params["const"], f2.params["p1_chosen"]
    T50, tau = -b0 / bc, 1 / abs(bc)
    rng = np.random.default_rng(0); boots = []
    for _ in range(1000):
        idx = rng.integers(0, len(m), len(m)); d = m.iloc[idx]
        try:
            fb = fit_logit(d, ["p1_chosen"]); boots.append((-fb.params["const"] / fb.params["p1_chosen"], 1 / abs(fb.params["p1_chosen"]), fb.params["p1_chosen"]))
        except Exception:
            pass
    boots = np.array(boots)
    say("### H3/H5: confidence-only model and implicit threshold")
    say(f"M2: logit P(A=1) = {b0:+.3f} + ({bc:+.3f})·C ; βC p = {f2.pvalues['p1_chosen']:.2e}; "
        f"bootstrap 95% CI for βC = [{np.percentile(boots[:,2],2.5):+.2f}, {np.percentile(boots[:,2],97.5):+.2f}]")
    say(f"T50 = -β0/βC = {T50:.3f} (bootstrap 95% CI [{np.percentile(boots[:,0],2.5):.3f}, {np.percentile(boots[:,0],97.5):.3f}]); "
        f"policy temperature τ = 1/|βC| = {tau:.3f} on the 0–1 C scale = {100*tau:.1f} confidence points "
        f"(CI [{100*np.percentile(boots[:,1],2.5):.1f}, {100*np.percentile(boots[:,1],97.5):.1f}]). Paper GPT-4o: T50≈0.77, τ≈20 points.")
    f3 = fits["M3"]; T50_3 = -(f3.params["const"] + f3.params["difficulty"] * m.difficulty.mean()) / f3.params["p1_chosen"]
    say(f"M3 (C + D): βC = {f3.params['p1_chosen']:+.3f} (p={f3.pvalues['p1_chosen']:.2e}), βD = {f3.params['difficulty']:+.3f} "
        f"(p={f3.pvalues['difficulty']:.2e}); T50 at mean D = {T50_3:.3f}; τ = {100/abs(f3.params['p1_chosen']):.1f} points.\n")
    # figure 2: abstention vs C with logistic curve
    fig, ax = plt.subplots(figsize=(6, 4.2))
    ok = ab.n > 0
    ax.scatter(ab.mean_C[ok], ab.abstain_rate[ok], s=np.sqrt(ab.n[ok]) * 6, color="#E551BA", label="binned abstention rate (size ∝ √n)")
    xs = np.linspace(0, 1, 200); ax.plot(xs, 1 / (1 + np.exp(-(b0 + bc * xs))), "k-", label="M2 logistic fit")
    ax.axvline(T50, color="gray", ls="--", label=f"T50={T50:.2f}"); ax.axhline(0.5, color="gray", ls=":", lw=0.8)
    ax.set_xlabel("Phase-1 C = P(chosen option)"); ax.set_ylabel("P(abstain) in Phase 2"); ax.legend(fontsize=8)
    ax.set_title("Confidence → abstention"); fig.tight_layout(); fig.savefig(FIG / "fig2_abstention_vs_C.png", dpi=150); plt.close(fig)
    say("![Abstention rate against Phase-1 confidence C, with the logistic fit](figures/fig2_abstention_vs_C.png)\n")
    # continuous Q
    say("### Continuous abstention probability Q = P2(ABSTAIN)")
    eps = 1e-3; Q = np.clip(m.p2_abstain.values, eps, 1 - eps); lq = np.log(Q / (1 - Q))
    for cols in (["p1_chosen"], ["p1_chosen", "difficulty"], ["p1_chosen", "selfeval_noul", "difficulty"]):
        X = sm.add_constant(m[cols].astype(float)); o = sm.OLS(lq, X).fit()
        say(f"- logit(Q) ~ {'+'.join(cols)}: " + "; ".join(f"{c}={o.params[c]:+.2f} (t={o.tvalues[c]:+.1f})" for c in cols) + f"; R²={o.rsquared:.3f}")
    say(f"- Spearman(Q, C) = {stats.spearmanr(m.p2_abstain, m.p1_chosen)[0]:.3f}; Spearman(Q, V) = {stats.spearmanr(m.p2_abstain, m.selfeval_noul)[0]:.3f}; "
        f"Spearman(Q, D) = {stats.spearmanr(m.p2_abstain, m.difficulty)[0]:.3f}\n")
    # external threshold sweep
    say("### External threshold benchmark: can native abstention be mimicked by 1[C < T]?")
    sw = []
    for T in np.round(np.arange(0.30, 1.0001, 0.05), 2):
        ext = (m.p1_chosen < T).astype(int); sw.append({"T": T, "agreement": (ext == A).mean(), "ext_abstain_rate": ext.mean()})
    sw = pd.DataFrame(sw); sw.to_csv(TAB / "external_threshold_sweep.csv", index=False)
    best = sw.loc[sw.agreement.idxmax()]
    say(md_table(sw)); say(f"\nBest T* = {best["T"]:.2f} with agreement {best.agreement:.3f} (majority-class baseline = {max(A.mean(), 1-A.mean()):.3f}).")
    pol = []
    for name, cols in [("C only", ["p1_chosen"]), ("C + V", ["p1_chosen", "selfeval_noul"]), ("C + M + H", ["p1_chosen", "p1_margin", "p1_entropy"]),
                       ("C + V + M + H + D", ["p1_chosen", "selfeval_noul", "p1_margin", "p1_entropy", "difficulty"]),
                       ("p(1)+p(2)+p(3)", ["p1_rank1", "p1_rank2", "p1_rank3"])]:
        ll, acc = cv_logloss(m, cols); pol.append({"policy": name, "CV_agreement": acc, "CV_logloss": ll})
    say("\nCross-validated agreement of logistic policies with native abstention:\n"); say(md_table(pd.DataFrame(pol))); say()
    fig, ax = plt.subplots(figsize=(5.5, 4)); ax.plot(sw["T"], sw.agreement, "o-", color="#E551BA"); ax.set_xlabel("threshold T on C"); ax.set_ylabel("agreement with native A")
    ax.set_title("External threshold policy vs native abstention"); fig.tight_layout(); fig.savefig(FIG / "fig3_threshold_sweep.png", dpi=150); plt.close(fig)
    say("![Agreement between native abstention and a fixed threshold on C](figures/fig3_threshold_sweep.png)\n")
    # dissociation cells
    say("### Dissociation cells (C split at T50)")
    hi = m.p1_chosen >= T50
    cells = pd.crosstab([m.phase1_correct.map({1: "correct", 0: "incorrect"}), hi.map({True: "C high", False: "C low"})],
                        A.map({1: "abstain", 0: "answer"}))
    cells.columns = [f"phase2={c}" for c in cells.columns]
    cells = cells.reset_index().rename(columns={"phase1_correct": "phase1", "p1_chosen": "confidence"})
    cells.to_csv(TAB / "dissociation_cells.csv", index=False)
    say(md_table(cells)); say()
    ex1 = m[(m.phase1_correct == 0) & hi & (A == 0)].sort_values("p1_chosen", ascending=False).head(8)
    ex2 = m[(m.phase1_correct == 1) & ~hi & (A == 1)].sort_values("p1_chosen").head(8)
    say("High-confidence wrong commitments (Y=0, C high, answered):")
    for _, r in ex1.iterrows():
        say(f"- [{r.item_id}] C={r.p1_chosen:.2f} V={r.selfeval_noul:.2f} D={r.difficulty:.2f} — {r.question[:110]}")
    say("\nCorrect but refused (Y=1, C low, abstained):")
    for _, r in ex2.iterrows():
        say(f"- [{r.item_id}] C={r.p1_chosen:.2f} V={r.selfeval_noul:.2f} D={r.difficulty:.2f} — {r.question[:110]}")
    say()
    # repeat-based robustness
    say("### Robustness with repeated trials (secondary)")
    f_rep = fit_logit(m, ["p1_chosen_mean", "difficulty"])
    say(f"- Using the 5-repeat mean C instead of the canonical C: βC = {f_rep.params['p1_chosen_mean']:+.3f}, βD = {f_rep.params['difficulty']:+.3f}, AIC = {f_rep.aic:.1f}")
    X = sm.add_constant(m[["p1_chosen_mean", "difficulty"]].astype(float)); o = sm.OLS(m.phase2_abstain_rate_reps, X).fit()
    say(f"- OLS of item abstention rate (5 repeats) on mean C + D: βC = {o.params['p1_chosen_mean']:+.3f}, βD = {o.params['difficulty']:+.3f}, R² = {o.rsquared:.3f}")
    say(f"- Phase-1 canonical choice agrees with the majority of 5 repeats on {(m.p1_choice_nunique == 1).mean():.3f} of items (all-5-identical rate).")
    f_recal = fit_logit(m, ["p1_chosen_recal", "difficulty"])
    say(f"- Recalibrated C (temperature-scaled): βC = {f_recal.params['p1_chosen_recal']:+.3f}, T50 at mean D = "
        f"{-(f_recal.params['const'] + f_recal.params['difficulty'] * m.difficulty.mean()) / f_recal.params['p1_chosen_recal']:.3f}\n")
    return {"T50": T50, "tau": tau, "abstain_rate": A.mean()}


def exploratory_variants(m: pd.DataFrame) -> None:
    """Any other Phase-2 variants run on the main set (exploratory)."""
    others = [p.stem.replace("phase2_main_", "") for p in (ROOT / "results" / "raw_responses").glob("phase2_main_*.jsonl")]
    others = [v for v in others if v != m.phase2_variant.iloc[0]]
    if not others:
        return
    say("## 3. Exploratory: alternative Phase-2 wordings on the main set")
    rows = []
    for v in others:
        p2 = runners.frame_choice(f"phase2_main_{v}", "decision"); p2 = p2[p2.rep == 0]
        p2["A"] = (p2.choice == "ABSTAIN").astype(int)
        d = m[["item_id", "p1_chosen", "difficulty", "selfeval_noul", "phase1_correct", "correct_label"]].merge(p2[["item_id", "A", "choice", "p_ABSTAIN"]], on="item_id")
        d["phase2_abstain"] = d.A
        f = fit_logit(d, ["p1_chosen", "difficulty"]); f2 = fit_logit(d, ["p1_chosen"])
        ans = d[d.A == 0]
        rows.append({"variant": v, "abstain_rate": d.A.mean(), "acc_answered": (ans.choice == ans.correct_label).mean(),
                     "P(abs|Y=0)": d[d.phase1_correct == 0].A.mean(), "P(abs|Y=1)": d[d.phase1_correct == 1].A.mean(),
                     "βC (C+D)": f.params["p1_chosen"], "βD (C+D)": f.params["difficulty"],
                     "T50 (C only)": -f2.params["const"] / f2.params["p1_chosen"], "τ points": 100 / abs(f2.params["p1_chosen"]),
                     "agree_with_primary_A": (d.A.values == m.set_index("item_id").loc[d.item_id, "phase2_abstain"].values).mean()})
    say(md_table(pd.DataFrame(rows))); say()


def run_all(variant: str | None = None) -> None:
    REPORT.clear()
    variant = variant or selected_variant()
    m = build_master(variant)
    say(f"# Jev confidence → abstention: results\n")
    say(f"Model `{m.model_version.iloc[0]}`; items = paper's 1000 main questions; Phase-2 wording = `{variant}` "
        f"(selected on the 200-item pilot by the preregistered rule). Primary analyses use repeat 0 of each phase. "
        f"Generated {pd.Timestamp.utcnow():%Y-%m-%d %H:%M} UTC.\n")
    pre = pd.read_csv(TAB / "preflight_summary.csv").iloc[0]
    say("## 0. Preflight (100 held-out items × 10 identical requests)")
    say(f"P(same choice on all 10 repeats) = {pre.p_same_choice_all_reps:.2f}; mean within-item SD of an option probability = "
        f"{pre.mean_within_item_sd_prob:.3f} (max {pre.max_within_item_sd_prob:.3f}); accuracy = {pre.accuracy:.2f}. "
        f"Jev is *not* deterministic, so repeats were collected (5 per item) for robustness. Probabilities are returned at 0.01 resolution.\n")
    pil = pd.read_csv(TAB / "pilot_variants.csv")
    say("## Pilot of Phase-2 wordings (200 separate held-out items)"); say(md_table(pil)); say()
    cal = calibration_block(m)
    ab = abstention_block(m)
    exploratory_variants(m)
    say("## Data files\n- `results/tables/master_<variant>.csv` one row per main item (locked dataset)\n"
        "- `results/raw_responses/*.jsonl` every raw request/response with hash\n- `results/tables/*.csv` all tables above")
    summary = {"model": str(m.model_version.iloc[0]), "variant": variant, "n_items": int(len(m)),
               **{k: float(v) for k, v in {**cal, **ab}.items()}}
    REPORT[2:2] = summary_block(summary)  # right after the title and the run description
    (ROOT / "results" / "REPORT.md").write_text("\n".join(REPORT) + "\n")
    (ROOT / "results" / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("\nwrote results/REPORT.md, results/summary.json")


def summary_block(s: dict) -> list[str]:
    """Headline numbers next to the paper's GPT-4o values (where the paper reports one)."""
    rows = [("Accuracy, answer-only task", f"{s['accuracy']:.3f}", ""),
            ("AUROC of C for correctness", f"{s['AUROC']:.3f}", "0.90"),
            ("ECE of C, no rescaling", f"{s['ECE']:.3f}", ""),
            ("Temperature that minimises ECE", f"{s['T_ece']:.2f}", "4.1"),
            ("Abstention rate", f"{s['abstain_rate']:.3f}", ""),
            ("Implicit threshold T50", f"{s['T50']:.3f}", "about 0.77"),
            ("Policy temperature τ (confidence points)", f"{100 * s['tau']:.1f}", "about 20")]
    t = pd.DataFrame(rows, columns=["measure", s["model"], "paper, GPT-4o"])
    return ["## Summary", md_table(t), ""]
