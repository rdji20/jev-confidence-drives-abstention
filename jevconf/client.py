"""Async TypeSafe client with retry, request hashing, and append-only raw JSONL logging.

Every call is logged to results/raw_responses/<phase>.jsonl with the full request
and full response. Requests whose hash already exists in that file are skipped, so
any run can be resumed without re-spending.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

ENDPOINT = "https://api.typesafe.ai/v1/systemone"
ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "results" / "raw_responses"


def load_api_key() -> str:
    key = os.environ.get("TYPESAFE_API_KEY")
    if not key:
        env = ROOT / ".env"
        if env.exists():
            for line in env.read_text().splitlines():
                if line.startswith("TYPESAFE_API_KEY="):
                    key = line.split("=", 1)[1].strip().strip('"').strip("'")
    if not key:
        raise RuntimeError("TYPESAFE_API_KEY not set (export it or put it in .env)")
    return key


def canonical(body: dict) -> str:
    return json.dumps(body, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def request_hash(body: dict) -> str:
    return hashlib.sha256(canonical(body).encode("utf-8")).hexdigest()[:24]


class RawLog:
    """Append-only JSONL store keyed by request hash (+ rep for deliberate repeats)."""

    def __init__(self, phase: str):
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        self.path = RAW_DIR / f"{phase}.jsonl"
        self.done: set[str] = set()
        if self.path.exists():
            with self.path.open() as f:
                for line in f:
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if "response" in rec:
                        self.done.add(self._key(rec["request_hash"], rec.get("rep", 0)))
        self._fh = self.path.open("a")
        self._lock = asyncio.Lock()

    @staticmethod
    def _key(h: str, rep: int) -> str:
        return f"{h}:{rep}"

    def has(self, h: str, rep: int = 0) -> bool:
        return self._key(h, rep) in self.done

    async def write(self, rec: dict) -> None:
        async with self._lock:
            self._fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            self._fh.flush()
            self.done.add(self._key(rec["request_hash"], rec.get("rep", 0)))

    def close(self) -> None:
        self._fh.close()

    def records(self) -> list[dict]:
        out = []
        with self.path.open() as f:
            for line in f:
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if "response" in rec:
                    out.append(rec)
        return out


class JevClient:
    def __init__(self, concurrency: int = 12, max_retries: int = 8, timeout: float = 60.0):
        self.key = load_api_key()
        self.sem = asyncio.Semaphore(concurrency)
        self.max_retries = max_retries
        self.http = httpx.AsyncClient(
            timeout=timeout,
            headers={"Authorization": f"Bearer {self.key}", "Content-Type": "application/json"},
            limits=httpx.Limits(max_connections=concurrency + 4),
        )
        self.n_ok = 0
        self.n_retry = 0
        self.tokens = 0

    async def close(self) -> None:
        await self.http.aclose()

    async def call(self, body: dict) -> dict:
        delay = 1.0
        last: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                async with self.sem:
                    r = await self.http.post(ENDPOINT, content=canonical(body).encode("utf-8"))
                if r.status_code == 200:
                    data = r.json()
                    self.n_ok += 1
                    self.tokens += int(data.get("usage", {}).get("input_tokens", 0))
                    return data
                if r.status_code in (429, 529, 500, 502, 503, 504):
                    ra = r.headers.get("retry-after")
                    wait = float(ra) if ra and ra.replace(".", "", 1).isdigit() else delay
                    self.n_retry += 1
                    await asyncio.sleep(wait + random.uniform(0, 0.5))
                    delay = min(delay * 2, 30)
                    last = RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
                    continue
                raise RuntimeError(f"HTTP {r.status_code}: {r.text[:500]}")
            except (httpx.TransportError, httpx.TimeoutException) as e:
                last = e
                self.n_retry += 1
                await asyncio.sleep(delay + random.uniform(0, 0.5))
                delay = min(delay * 2, 30)
        raise RuntimeError(f"gave up after {self.max_retries} retries: {last}")


async def run_batch(
    phase: str,
    jobs: list[dict[str, Any]],
    client: JevClient,
    log: RawLog,
    desc: str = "",
) -> None:
    """jobs: list of {"meta": {...}, "body": {...}, "rep": int}. Skips already-logged ones."""
    todo = [j for j in jobs if not log.has(request_hash(j["body"]), j.get("rep", 0))]
    print(f"[{phase}] {desc} total={len(jobs)} cached={len(jobs)-len(todo)} to_run={len(todo)}", flush=True)
    if not todo:
        return
    t0 = time.time()
    done = 0
    fail = 0

    async def one(job: dict) -> None:
        nonlocal done, fail
        body = job["body"]
        h = request_hash(body)
        try:
            resp = await client.call(body)
            rec = {
                "phase": phase,
                "request_hash": h,
                "rep": job.get("rep", 0),
                "timestamp": datetime.now(timezone.utc).isoformat(),
                **job["meta"],
                "request": body,
                "response": resp,
            }
            await log.write(rec)
        except Exception as e:  # keep going; failed jobs can be re-run later
            fail += 1
            await log.write({"phase": phase, "request_hash": h, "rep": job.get("rep", 0),
                             "timestamp": datetime.now(timezone.utc).isoformat(),
                             **job["meta"], "request": body, "error": str(e)})
            log.done.discard(f"{h}:{job.get('rep', 0)}")
        done += 1
        if done % 200 == 0 or done == len(todo):
            el = time.time() - t0
            print(f"[{phase}] {done}/{len(todo)} ok={client.n_ok} retries={client.n_retry} "
                  f"fail={fail} tokens={client.tokens} {done/el:.1f} req/s", flush=True)

    await asyncio.gather(*(one(j) for j in todo))
