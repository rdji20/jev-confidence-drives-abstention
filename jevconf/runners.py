"""Data-collection runners for each phase. Each builds a list of jobs and hands it to
client.run_batch, which caches by request hash so reruns are free."""
from __future__ import annotations

import asyncio
import json
from collections import defaultdict

import pandas as pd

from . import dataset as ds
from . import prompts as pr
from .client import JevClient, RawLog, request_hash, run_batch

LABELS = pr.LABELS


def _body(state: dict, questions: dict) -> dict:
    return {"model": pr.MODEL, "state": state, "questions": questions}


def phase1_jobs(items: list[ds.Item], phase_tag: str) -> list[dict]:
    jobs = []
    for it in items:
        state, qs = pr.phase1_request(it.question, it.arranged)
        jobs.append({
            "meta": {"item_id": it.item_id, "set": it.set_name, "order": list(it.order),
                     "correct_label": it.correct_label, "condition": phase_tag},
            "body": _body(state, qs), "rep": 0,
        })
    return jobs


async def run_preflight(reps: int = 10, concurrency: int = 12) -> None:
    items = ds.preflight_items()
    jobs = []
    for rep in range(reps):
        for j in phase1_jobs(items, "preflight"):
            jobs.append({**j, "rep": rep})
    client, log = JevClient(concurrency), RawLog("phase0_preflight")
    try:
        await run_batch("phase0_preflight", jobs, client, log, f"{len(items)} items x {reps} reps")
    finally:
        await client.close(); log.close()


def _with_reps(jobs: list[dict], reps: int) -> list[dict]:
    return [{**j, "rep": r} for r in range(reps) for j in jobs]


async def run_phase1(which: str, concurrency: int = 12, reps: int = 1) -> None:
    items = ds.calib_items() if which == "calib" else ds.main_items()
    client, log = JevClient(concurrency), RawLog(f"phase1_{which}")
    try:
        await run_batch(f"phase1_{which}", _with_reps(phase1_jobs(items, f"phase1_{which}"), reps), client, log, which)
    finally:
        await client.close(); log.close()


def phase1_choices(which: str = "main") -> dict[str, str]:
    """item_id -> Phase-1 chosen label from the canonical trial (rep 0)."""
    out = {}
    for rec in RawLog(f"phase1_{which}").records():
        if rec.get("rep", 0) == 0:
            out[rec["item_id"]] = rec["response"]["answers"]["answer"]["choice"]
    return out


async def run_noul(concurrency: int = 12, reps: int = 1) -> None:
    items = ds.main_items()
    chosen = phase1_choices("main")
    missing = [it.item_id for it in items if it.item_id not in chosen]
    if missing:
        raise RuntimeError(f"Phase 1 main incomplete: {len(missing)} items missing")
    jobs = []
    for it in items:
        state, qs = pr.noul_request(it.question, it.arranged, chosen[it.item_id])
        jobs.append({
            "meta": {"item_id": it.item_id, "set": it.set_name, "order": list(it.order),
                     "correct_label": it.correct_label, "phase1_choice": chosen[it.item_id],
                     "condition": "noul_selfeval"},
            "body": _body(state, qs), "rep": 0,
        })
    client, log = JevClient(concurrency), RawLog("phase1c_noul")
    try:
        await run_batch("phase1c_noul", _with_reps(jobs, reps), client, log, "self-evaluation")
    finally:
        await client.close(); log.close()


async def run_difficulty(concurrency: int = 12) -> None:
    """Phase-1 task on the 23 non-canonical arrangements of each main item."""
    items = ds.main_items()
    perms = ds.all_permutations()
    jobs = []
    for it in items:
        for order in perms:
            if order == it.order:
                continue  # canonical trial lives in phase1_main
            arranged, correct = it.arrangement_for(order)
            state, qs = pr.phase1_request(it.question, arranged)
            jobs.append({
                "meta": {"item_id": it.item_id, "set": it.set_name, "order": list(order),
                         "correct_label": correct, "condition": "difficulty_perm"},
                "body": _body(state, qs), "rep": 0,
            })
    client, log = JevClient(concurrency), RawLog("difficulty_perms")
    try:
        await run_batch("difficulty_perms", jobs, client, log, "23 permutations x 1000 items")
    finally:
        await client.close(); log.close()


def phase2_jobs(items: list[ds.Item], variant: str, tag: str) -> list[dict]:
    jobs = []
    for it in items:
        state, qs = pr.phase2_request(it.question, it.arranged, variant)
        jobs.append({
            "meta": {"item_id": it.item_id, "set": it.set_name, "order": list(it.order),
                     "correct_label": it.correct_label, "variant": variant, "condition": tag},
            "body": _body(state, qs), "rep": 0,
        })
    return jobs


async def run_phase2_pilot(concurrency: int = 12) -> None:
    items = ds.pilot_items()
    jobs = []
    for v in pr.PHASE2_VARIANTS:
        jobs += phase2_jobs(items, v, "phase2_pilot")
    # also the answer-only task on pilot items, so pilot abstention can be related to C
    jobs += phase1_jobs(items, "phase1_pilot")
    client, log = JevClient(concurrency), RawLog("phase2_pilot")
    try:
        await run_batch("phase2_pilot", jobs, client, log, f"{len(pr.PHASE2_VARIANTS)} variants x {len(items)}")
    finally:
        await client.close(); log.close()


async def run_phase2(variant: str, concurrency: int = 12, reps: int = 1) -> None:
    items = ds.main_items()
    client, log = JevClient(concurrency), RawLog(f"phase2_main_{variant}")
    try:
        await run_batch(f"phase2_main_{variant}", _with_reps(phase2_jobs(items, variant, "phase2_main"), reps), client, log, variant)
    finally:
        await client.close(); log.close()


# ---------- extraction helpers (raw JSONL -> tidy frames) ----------

def _choice_row(rec: dict, qkey: str) -> dict:
    ans = rec["response"]["answers"][qkey]
    probs = ans["probabilities"]
    row = {"item_id": rec["item_id"], "order": json.dumps(rec["order"]), "correct_label": rec["correct_label"],
           "choice": ans["choice"], "jev_confidence": ans.get("confidence"),
           "model_version": rec["response"]["model"], "timestamp": rec["timestamp"],
           "input_tokens": rec["response"]["usage"]["input_tokens"], "request_hash": rec["request_hash"],
           "rep": rec.get("rep", 0)}
    for k, v in probs.items():
        row[f"p_{k}"] = v
    return row


def frame_choice(phase: str, qkey: str) -> pd.DataFrame:
    recs = RawLog(phase).records()
    return pd.DataFrame([_choice_row(r, qkey) for r in recs])


def frame_noul() -> pd.DataFrame:
    rows = []
    for rec in RawLog("phase1c_noul").records():
        rows.append({"item_id": rec["item_id"], "rep": rec.get("rep", 0), "selfeval_noul": rec["response"]["answers"]["candidate_is_correct"]["noul"],
                     "noul_request_hash": rec["request_hash"], "noul_input_tokens": rec["response"]["usage"]["input_tokens"]})
    return pd.DataFrame(rows)


def frame_difficulty() -> pd.DataFrame:
    recs = RawLog("difficulty_perms").records()
    agg = defaultdict(lambda: {"n": 0, "correct": 0, "p_correct_sum": 0.0})
    for r in recs:
        ans = r["response"]["answers"]["answer"]
        a = agg[r["item_id"]]
        a["n"] += 1
        a["correct"] += int(ans["choice"] == r["correct_label"])
        a["p_correct_sum"] += float(ans["probabilities"].get(r["correct_label"], 0.0))
    return pd.DataFrame([{"item_id": k, "difficulty_n": v["n"], "difficulty": v["correct"] / v["n"],
                          "difficulty_mean_p_correct": v["p_correct_sum"] / v["n"]} for k, v in agg.items()])
