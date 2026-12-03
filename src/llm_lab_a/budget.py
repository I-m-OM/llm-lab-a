"""Spending guard for live API calls: model allowlist, token cap, dollar caps and a ledger.

Each call reserves its worst-case cost in the ledger before it is sent, then replaces that
reservation with the actual usage. A call that dies midway stays counted at the estimate.
"""

import json
import math
import os
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from llm_lab_a.prices import PRICES, cost_usd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
LEDGER_PATH = PROJECT_ROOT / ".lab_cost_ledger.json"

# One run is one Python process, however many clients it creates.
RUN_ID = uuid.uuid4().hex

DEFAULT_MODEL = "claude-haiku-5-5"
DEFAULT_MAX_TOKENS = 512
DEFAULT_CAPS = {"LAB_CAP_RUN_USD": 0.05, "LAB_CAP_DAY_USD": 0.50, "LAB_CAP_TOTAL_USD": 5.00}


class BudgetExceeded(RuntimeError):
    """The next call could push spend past a cap, so it was not sent."""


class ModelNotAllowed(RuntimeError):
    """The model is not on the allowlist, or has no listed price."""


def _env_number(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    value = float(raw)
    # NaN would make every "over the cap?" comparison false.
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite number >= 0, got {raw!r}")
    return value


def check_model(model: str) -> None:
    extra = os.environ.get("LAB_ALLOW_MODELS", "")
    allowed = {DEFAULT_MODEL} | {m.strip() for m in extra.split(",") if m.strip()}
    if model not in allowed:
        raise ModelNotAllowed(
            f"Model {model!r} is not allowed. Allowed: {sorted(allowed)}. "
            "Add it with LAB_ALLOW_MODELS."
        )
    if model not in PRICES:
        raise ModelNotAllowed(f"Model {model!r} has no price in prices.py.")


def capped_max_tokens(requested: int | None = None) -> int:
    cap = int(_env_number("LAB_MAX_TOKENS", DEFAULT_MAX_TOKENS))
    return cap if requested is None else min(requested, cap)


def estimate_input_tokens(prompt: str) -> int:
    """Deliberately high: at most one token per UTF-8 byte, plus room for message framing."""
    return len(prompt.encode("utf-8")) + 200


@dataclass(frozen=True)
class Totals:
    run: float
    day: float
    total: float

    def __str__(self) -> str:
        return f"run ${self.run:.6f} | today (UTC) ${self.day:.6f} | total ${self.total:.6f}"


class BudgetGuard:
    def __init__(self, path: Path | None = None, run_id: str | None = None) -> None:
        self.path = Path(path or LEDGER_PATH)
        self.run_id = run_id or RUN_ID

    def totals(self) -> Totals:
        return self._totals(self._load())

    def reserve(self, model: str, input_tokens: int, max_tokens: int) -> str:
        """Record the worst-case cost of a call, or raise BudgetExceeded without recording."""
        check_model(model)
        estimate = cost_usd(model, input_tokens, max_tokens)
        with self._locked():
            entries = self._load()
            spent = self._totals(entries)
            for label, env_name, used in (
                ("per-run", "LAB_CAP_RUN_USD", spent.run),
                ("per-day", "LAB_CAP_DAY_USD", spent.day),
                ("total", "LAB_CAP_TOTAL_USD", spent.total),
            ):
                cap = _env_number(env_name, DEFAULT_CAPS[env_name])
                if used + estimate > cap:
                    raise BudgetExceeded(
                        f"Blocked: {label} cap ${cap:.4f} ({env_name}). Already spent "
                        f"${used:.6f}, this call could cost up to ${estimate:.6f}."
                    )
            entry_id = uuid.uuid4().hex
            entries.append(
                {
                    "id": entry_id,
                    "run_id": self.run_id,
                    "time": datetime.now(UTC).isoformat(),
                    "model": model,
                    "status": "reserved",
                    "input_tokens": input_tokens,
                    "output_tokens": max_tokens,
                    "cost_usd": estimate,
                }
            )
            self._save(entries)
        return entry_id

    def settle(self, entry_id: str, input_tokens: int, output_tokens: int) -> None:
        """Replace a reservation with the usage the API reported."""
        with self._locked():
            entries = self._load()
            entry = next(e for e in entries if e["id"] == entry_id)
            entry.update(
                status="actual",
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cost_usd=cost_usd(entry["model"], input_tokens, output_tokens),
            )
            self._save(entries)

    def release(self, entry_id: str) -> None:
        """Drop a reservation for a request the API rejected (rejected requests are not billed)."""
        with self._locked():
            self._save([e for e in self._load() if e["id"] != entry_id])

    def _totals(self, entries: list[dict]) -> Totals:
        today = datetime.now(UTC).date().isoformat()
        return Totals(
            run=sum(e["cost_usd"] for e in entries if e["run_id"] == self.run_id),
            day=sum(e["cost_usd"] for e in entries if e["time"].startswith(today)),
            total=sum(e["cost_usd"] for e in entries),
        )

    def _load(self) -> list[dict]:
        if not self.path.exists():
            return []
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))["entries"]
        except (ValueError, KeyError, TypeError) as exc:
            # Never treat a damaged ledger as zero spend.
            raise BudgetExceeded(f"Cost ledger {self.path} is unreadable; fix it first.") from exc

    def _save(self, entries: list[dict]) -> None:
        temp = self.path.with_name(self.path.name + ".tmp")
        temp.write_text(json.dumps({"entries": entries}, indent=2), encoding="utf-8")
        os.replace(temp, self.path)

    @contextmanager
    def _locked(self) -> Iterator[None]:
        """Stop two processes from both spending the same remaining budget."""
        lock = self.path.with_name(self.path.name + ".lock")
        deadline = time.monotonic() + 5
        while True:
            try:
                os.close(os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
                break
            except (FileExistsError, PermissionError):
                if time.monotonic() > deadline:
                    raise BudgetExceeded(
                        f"Ledger is locked. If no other run is active, delete {lock}."
                    ) from None
                time.sleep(0.05)
        try:
            yield
        finally:
            lock.unlink(missing_ok=True)
