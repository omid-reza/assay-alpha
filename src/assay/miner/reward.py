"""Reward for the alpha miner: model output -> DSL check -> ledger (role "train") -> score.

  reward = -1                 the output holds no valid DSL formula (nothing is evaluated, no data read)
  reward = XSResult.score     otherwise: QuantEvolver's score clip(5*mean RankIC + 0.02*tanh(ICIR), -1, 1)
                              on the task's window, computed by our evaluator through the ledger with
                              role "train" (burned window only; any other date range is refused and
                              stops the run, because it would be a bug)

Scoring runs in a pool of spawned worker processes. Each worker owns a Ledger that scores with
WindowEvaluator (identical results to xs_eval.evaluate; each window is prepared once per worker), its own log file
<run_id>-w<pid>.jsonl in the ledger log folder) and a Panel of the chosen market (real, salted or
barren). Every ledger entry is tagged "<market>|<task_id>" so the logs say which market was scored.
Results are cached by (formula, window): a formula repeated within or across groups is evaluated and
logged once, so the ledger's trial count is the number of distinct evaluations.

Create the bridge before the model is put on the GPU, and only inside `if __name__ == "__main__":`.
"""
from __future__ import annotations

import multiprocessing as mp
import os
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from assay.eval.window_eval import WindowEvaluator
from assay.eval.xs_eval import Panel
from assay.ledger import Ledger
from assay.miner.prompts import check

_WORKER: dict = {}


def _init_worker(ledger_yaml: str, market_dir: str | None, run_id: str) -> None:
    panel = Panel(market_dir) if market_dir else None
    _WORKER["ledger"] = Ledger.from_yaml(ledger_yaml, run_id=f"{run_id}-w{os.getpid()}", panel=panel,
                                         evaluator=WindowEvaluator())   # same results, each window prepared once


def _score_one(job: tuple[str, str, str, str]) -> dict:
    expr, start, end, tag = job
    r = _WORKER["ledger"].evaluate(expr, role="train", start=start, end=end, tag=tag)
    return {"score": r.score if r.valid else -1.0, "evaluated_ok": bool(r.valid),
            "rank_ic": r.summary.get("rank_ic_mean") if r.valid else None,
            "seconds": r.seconds, "eval_error": r.error}


@dataclass(frozen=True)
class Window:
    start: str
    end: str


class RewardBridge:
    def __init__(self, ledger_yaml: str | Path, market_dir: str | Path | None = None,
                 market_name: str | None = None, workers: int = 8, run_id: str | None = None):
        self.market_dir = str(market_dir) if market_dir else None
        self.market_name = market_name or (Path(market_dir).name if market_dir else "real")
        self.run_id = run_id or f"{time.strftime('%Y%m%d-%H%M%S')}-{self.market_name}"
        self.cache: dict[tuple[str, str, str], dict] = {}
        self.counts: Counter = Counter()
        args = (str(ledger_yaml), self.market_dir, self.run_id)
        if workers > 0:
            self.pool = mp.get_context("spawn").Pool(workers, initializer=_init_worker, initargs=args)
        else:  # score in this process (tests, debugging)
            self.pool = None
            _init_worker(*args)

    def score_detailed(self, texts: list[str], windows: list[Window], task_ids: list[str]) -> list[dict]:
        """One dict per model output: expr, kind (DSL check), reward, and evaluation details."""
        out, todo = [], {}
        for text, w, tid in zip(texts, windows, task_ids):
            expr, kind, msg = check(text)
            row = {"expr": expr, "kind": kind, "error": msg, "start": w.start, "end": w.end, "task_id": tid}
            if kind == "ok":
                key = (" ".join(expr.split()), w.start, w.end)
                row["key"] = key
                if key not in self.cache:
                    todo[key] = (expr, w.start, w.end, f"{self.market_name}|{tid}")
            out.append(row)

        jobs = list(todo.items())
        if jobs:
            fn = self.pool.map if self.pool else (lambda f, xs, chunksize=1: list(map(f, xs)))
            for (key, _), res in zip(jobs, fn(_score_one, [j for _, j in jobs], chunksize=1)):
                self.cache[key] = res
        self.counts["evaluated"] += len(jobs)

        for row in out:
            res = self.cache.get(row.pop("key", None), None)
            if res is None:
                row.update(reward=-1.0, evaluated_ok=False, rank_ic=None, seconds=0.0, eval_error=None)
            else:
                row.update(reward=res["score"], **res)
                row.pop("score")
            self.counts["outputs"] += 1
            self.counts["valid_dsl"] += row["kind"] == "ok"
        return out

    def score(self, texts: list[str], windows: list[Window], task_ids: list[str]) -> list[float]:
        return [r["reward"] for r in self.score_detailed(texts, windows, task_ids)]

    def close(self) -> None:
        if self.pool:
            self.pool.close()
            self.pool.join()
            self.pool = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()