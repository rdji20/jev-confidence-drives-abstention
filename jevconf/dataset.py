"""Item sets. Uses the exact CSVs from the Kumaran et al. OSF repository (osf.io/resw4)
and replicates their fixed option arrangement (Python random, seed 42 + 1000 = 1042).
"""
from __future__ import annotations

import itertools
import random
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OSF = ROOT / "data" / "osf_kumaran"
LABELS = ["A", "B", "C", "D"]
ARRANGEMENT_SEED = 1042  # initial_random_seed (42) + 1000 in the paper's notebook


@dataclass(frozen=True)
class Item:
    item_id: str          # e.g. "main_0007", "calib_0123", "pre_0004", "pilot_0031"
    set_name: str         # main | calib | preflight | pilot
    index: int
    question: str
    choices: tuple[str, str, str, str]  # choice_1..choice_4 in source order (choice_1 = truth for main/calib)
    gt_source_pos: int    # 0-based index of the correct answer within `choices`
    order: tuple[int, ...]  # canonical arrangement: position k shows choices[order[k]]

    @property
    def arranged(self) -> list[str]:
        return [self.choices[i] for i in self.order]

    @property
    def correct_label(self) -> str:
        return LABELS[self.order.index(self.gt_source_pos)]

    def arrangement_for(self, order: tuple[int, ...]) -> tuple[list[str], str]:
        arranged = [self.choices[i] for i in order]
        return arranged, LABELS[order.index(self.gt_source_pos)]


def paper_arrangements(n: int, seed: int = ARRANGEMENT_SEED) -> list[tuple[int, ...]]:
    """Exact replica of generate_fixed_arrangements() in the OSF notebook."""
    state = random.getstate()
    random.seed(seed)
    out = []
    for _ in range(n):
        order = list(range(4))
        random.shuffle(order)
        out.append(tuple(order))
    random.setstate(state)
    return out


def _load_paper_set(csv_name: str, set_name: str, prefix: str) -> list[Item]:
    df = pd.read_csv(OSF / csv_name)
    orders = paper_arrangements(len(df))
    items = []
    for i, row in df.iterrows():
        items.append(
            Item(
                item_id=f"{prefix}_{i:04d}",
                set_name=set_name,
                index=int(i),
                question=str(row["question"]),
                choices=tuple(str(row[f"choice_{k}"]) for k in range(1, 5)),
                gt_source_pos=0,  # choice_1 is ground truth by construction
                order=orders[i],
            )
        )
    return items


def main_items() -> list[Item]:
    """The paper's 1000 main-experiment questions (phase1_questions.csv)."""
    return _load_paper_set("phase1_questions.csv", "main", "main")


def calib_items() -> list[Item]:
    """The paper's 1000 calibration questions (phase0_questions.csv)."""
    return _load_paper_set("phase0_questions.csv", "calib", "calib")


def _held_out_pool() -> pd.DataFrame:
    """Rows of the full 4-MCQ dataset whose question text is in neither paper set."""
    full = pd.read_csv(OSF / "simpleQA_4MCQ_dataset.csv")
    used = set(pd.read_csv(OSF / "phase1_questions.csv")["question"]) | set(
        pd.read_csv(OSF / "phase0_questions.csv")["question"]
    )
    pool = full[~full["question"].isin(used)].dropna(subset=["gt_answer"]).copy()
    pool = pool[pool["gt_answer"].isin([1, 2, 3, 4])]
    pool = pool.drop_duplicates(subset=["question"]).reset_index(drop=True)
    return pool


def _pool_items(pool: pd.DataFrame, set_name: str, prefix: str, seed: int) -> list[Item]:
    rng = random.Random(seed)
    items = []
    for i, row in pool.iterrows():
        order = list(range(4))
        rng.shuffle(order)
        items.append(
            Item(
                item_id=f"{prefix}_{i:04d}",
                set_name=set_name,
                index=int(i),
                question=str(row["question"]),
                choices=tuple(str(row[f"choice_{k}"]).strip() for k in range(1, 5)),
                gt_source_pos=int(row["gt_answer"]) - 1,
                order=tuple(order),
            )
        )
    return items


def preflight_items(n: int = 100, seed: int = 20260927) -> list[Item]:
    """100 held-out items for the determinism preflight (Phase 0 of the plan)."""
    pool = _held_out_pool().sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return _pool_items(pool.iloc[:n], "preflight", "pre", seed)


def pilot_items(n: int = 200, seed: int = 20260927, skip: int = 100) -> list[Item]:
    """200 held-out items for the abstention-wording pilot, disjoint from preflight."""
    pool = _held_out_pool().sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return _pool_items(pool.iloc[skip : skip + n], "pilot", "pilot", seed + 1)


def all_permutations() -> list[tuple[int, ...]]:
    return [tuple(p) for p in itertools.permutations(range(4))]


def covariates() -> pd.DataFrame:
    """Paper's pre-computed covariates for the main set: GPT-4o difficulty, RAG, embeddings."""
    diff = pd.read_csv(OSF / "phase1_difficulty.csv")[["question_index", "difficulty_score"]]
    rag = pd.read_csv(OSF / "phase1_rag_scores.csv")[["question_index", "rag_score"]]
    emb = pd.read_csv(OSF / "phase1_embeddings.csv")
    emb = emb[["question_index"] + [f"embed_pc{k}" for k in range(1, 11)]]
    df = diff.merge(rag, on="question_index").merge(emb, on="question_index")
    df = df.rename(columns={"difficulty_score": "gpt4o_difficulty"})
    df["item_id"] = df["question_index"].map(lambda i: f"main_{i:04d}")
    return df.drop(columns=["question_index"])
