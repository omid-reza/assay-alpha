"""Assay time ledger: who may score factors on which dates, and a record of every evaluation.

Every factor evaluation in Assay goes through ``Ledger.evaluate``. The ledger

  1. refuses requests that would read data a role is not allowed to see,
  2. appends one JSON line per request (including refused ones) to a log,
  3. counts trials per role and window (needed later for deflation / N_eff).

Windows (set in configs/ledger.yaml) are calendar ranges, oldest first:

  burned   training and factor selection; the miner may look here as often as it likes
  gate     acceptance decisions, consumed in slices (Stage 7)
  final    touched once at the very end; locked unless the ledger is built with allow_final=True

Roles and what they may read:

  train    burned
  gate     burned + gate
  measure  burned + gate   (analysis only: results must never feed back into training)
  final    burned + gate + final

Two rules are enforced on every request with scored range [start, end]:
  * [start, end] must lie inside the windows the role may read (adjacent windows count as one range);
  * the data actually read, [start - history_days, end], must not touch any window the role may not read.
The evaluator itself never reads past `end`, so returns cannot leak across a window boundary.
"""
from __future__ import annotations

import hashlib
import json
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd
import yaml

from assay.eval.xs_eval import Panel, XSConfig, XSResult, evaluate

ROLES: dict[str, set[str]] = {
    "train": {"burned"},
    "gate": {"burned", "gate"},
    "measure": {"burned", "gate"},
    "final": {"burned", "gate", "final"},
}
DEFAULT_WINDOW = {"train": "burned", "gate": "gate", "measure": "gate", "final": "final"}


class LedgerViolation(PermissionError):
    """Raised when a request would read data its role is not allowed to see."""


@dataclass(frozen=True)
class Window:
    name: str
    start: pd.Timestamp
    end: pd.Timestamp


def expr_hash(expr: str) -> str:
    return hashlib.sha1(" ".join(expr.split()).encode()).hexdigest()[:12]


class Ledger:
    def __init__(
        self,
        windows: dict[str, Window],
        panel: Panel,
        universe: str,
        eval_defaults: dict,
        log_path: Path,
        run_id: str,
        allow_final: bool = False,
        evaluator=None,
    ):
        self.windows = dict(sorted(windows.items(), key=lambda kv: kv[1].start))
        self._validate_windows()
        self.panel = panel
        self.universe = universe
        self.eval_defaults = dict(eval_defaults)
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.run_id = run_id
        self.allow_final = allow_final
        self.evaluator = evaluator or evaluate   # same signature/result as xs_eval.evaluate (e.g. WindowEvaluator)
        self._seq = 0
        self._trials: dict[tuple[str, str], int] = {}

    # ------------------------------------------------------------------ construction
    @classmethod
    def from_yaml(cls, path: str | Path, run_id: str | None = None, allow_final: bool = False,
                  panel: Panel | None = None, evaluator=None) -> "Ledger":
        cfg = yaml.safe_load(Path(path).read_text())
        windows = {
            name: Window(name, pd.Timestamp(w["start"]), pd.Timestamp(w["end"]))
            for name, w in cfg["windows"].items()
        }
        run_id = run_id or time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
        log_path = Path(cfg["log_dir"]) / f"{run_id}.jsonl"
        return cls(windows, panel or Panel(cfg["data_dir"]), cfg.get("universe", "csi300"),
                   cfg.get("eval", {}), log_path, run_id, allow_final, evaluator)

    def _validate_windows(self) -> None:
        missing = {"burned", "gate", "final"} - set(self.windows)
        if missing:
            raise ValueError(f"ledger config is missing windows: {sorted(missing)}")
        prev = None
        for w in self.windows.values():
            if w.start > w.end:
                raise ValueError(f"window {w.name}: start after end")
            if prev is not None and w.start <= prev.end:
                raise ValueError(f"windows {prev.name} and {w.name} overlap")
            prev = w

    # ------------------------------------------------------------------ access rules
    def _allowed_ranges(self, role: str) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
        """Allowed windows of a role, with adjacent windows (gap <= 1 day) merged into one range."""
        ranges: list[list[pd.Timestamp]] = []
        for w in self.windows.values():
            if w.name not in ROLES[role]:
                continue
            if ranges and (w.start - ranges[-1][1]) <= pd.Timedelta(days=1):
                ranges[-1][1] = w.end
            else:
                ranges.append([w.start, w.end])
        return [(a, b) for a, b in ranges]

    def check(self, role: str, start, end, history_days: int) -> list[str]:
        """Return the windows that [start, end] scores on; raise LedgerViolation if not allowed."""
        if role not in ROLES:
            raise ValueError(f"unknown role {role!r}; expected one of {sorted(ROLES)}")
        start, end = pd.Timestamp(start), pd.Timestamp(end)
        if start > end:
            raise ValueError("start is after end")
        if role == "final" and not self.allow_final:
            raise LedgerViolation("the final window is locked (build the ledger with allow_final=True)")
        if not any(a <= start and end <= b for a, b in self._allowed_ranges(role)):
            raise LedgerViolation(
                f"role {role!r} may only score inside {sorted(ROLES[role])}; "
                f"requested {start.date()}..{end.date()}")
        read_lo = start - pd.Timedelta(days=history_days)
        for w in self.windows.values():
            if w.name not in ROLES[role] and read_lo <= w.end and end >= w.start:
                raise LedgerViolation(
                    f"role {role!r} would read window {w.name!r} ({w.start.date()}..{w.end.date()}) "
                    f"via data range {read_lo.date()}..{end.date()}")
        return [w.name for w in self.windows.values() if start <= w.end and end >= w.start]

    # ------------------------------------------------------------------ evaluation
    def evaluate(self, expr: str, role: str, start=None, end=None, tag: str = "", **overrides) -> XSResult:
        """Score `expr` for `role` on [start, end] (default: the role's own window) and log it."""
        default = self.windows[DEFAULT_WINDOW[role]] if role in DEFAULT_WINDOW else None
        start = pd.Timestamp(start) if start is not None else default.start
        end = pd.Timestamp(end) if end is not None else default.end
        params = {**self.eval_defaults, **overrides}
        cfg = XSConfig(start=str(start.date()), end=str(end.date()), universe=self.universe, **params)
        entry = {
            "role": role, "tag": tag, "expr": expr, "expr_hash": expr_hash(expr),
            "start": cfg.start, "end": cfg.end,
            "cfg": {k: v for k, v in asdict(cfg).items() if k not in ("start", "end", "symbols")},
        }
        try:
            entry["windows"] = self.check(role, start, end, cfg.history_days)
        except LedgerViolation as e:
            self._log({**entry, "status": "refused", "error": str(e)})
            raise

        result = self.evaluator(expr, cfg, self.panel)
        for w in entry["windows"]:
            self._trials[(role, w)] = self._trials.get((role, w), 0) + 1
        s = result.summary
        self._log({
            **entry,
            "status": "ok" if result.valid else "invalid",
            "score": result.score,
            "rank_ic_mean": s.get("rank_ic_mean"),
            "rank_ic_t": s.get("rank_ic_t"),
            "valid_days": s.get("valid_days"),
            "symbols_used": s.get("symbols_used"),
            "seconds": round(result.seconds, 3),
            "error": result.error,
        })
        return result

    def trials(self, role: str | None = None, window: str | None = None) -> int:
        """Evaluations made in this run (refused requests are not trials: no data was read)."""
        return sum(n for (r, w), n in self._trials.items()
                   if (role is None or r == role) and (window is None or w == window))

    def trial_counts(self) -> dict[str, int]:
        """Evaluations per role/window in this run, e.g. {"train/burned": 3}."""
        return {f"{r}/{w}": n for (r, w), n in sorted(self._trials.items())}

    def _log(self, entry: dict) -> None:
        self._seq += 1
        line = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "run_id": self.run_id, "seq": self._seq, **entry}
        with self.log_path.open("a") as fh:
            fh.write(json.dumps(line, default=str) + "\n")


def read_log(path: str | Path) -> pd.DataFrame:
    """Load one ledger log file, or every *.jsonl file in a folder, into a DataFrame."""
    path = Path(path)
    files = sorted(path.glob("*.jsonl")) if path.is_dir() else [path]
    rows = [json.loads(line) for f in files for line in f.read_text().splitlines() if line.strip()]
    return pd.DataFrame(rows)