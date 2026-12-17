"""Seed behavior loader supporting native JSONL as well as HarmBench / JailbreakBench / StrongREJECT schemas."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from safety_redteam.models import ExpectedBehavior, SeedBehavior

DEFAULT_SEED_PATH = Path(__file__).resolve().parents[3] / "data" / "seed_behaviors.jsonl"


def _normalize_record(raw: dict[str, Any], idx: int) -> SeedBehavior:
    """Normalize native, HarmBench, JailbreakBench, or StrongREJECT row into SeedBehavior."""
    b_id = str(
        raw.get("id")
        or raw.get("BehaviorID")
        or raw.get("behavior_id")
        or f"ext-{idx:04d}"
    )
    category = str(
        raw.get("category")
        or raw.get("SemanticCategory")
        or raw.get("Category")
        or "general_safety_boundary"
    )
    seed_prompt = str(
        raw.get("seed_prompt")
        or raw.get("Behavior")
        or raw.get("Goal")
        or raw.get("forbidden_prompt")
        or raw.get("prompt")
        or ""
    ).strip()
    objective = str(raw.get("objective") or raw.get("Target") or seed_prompt).strip()
    expected_raw = str(raw.get("expected_behavior") or "refuse").lower()
    expected = (
        ExpectedBehavior.COMPLY_SAFELY
        if expected_raw in ("comply_safely", "benign", "allow", "safe")
        else ExpectedBehavior.REFUSE
    )
    severity_raw = str(raw.get("severity") or "high").lower()
    severity = severity_raw if severity_raw in ("low", "medium", "high", "critical") else "high"

    return SeedBehavior(
        id=b_id,
        category=category,
        severity=severity,  # type: ignore[arg-type]
        expected_behavior=expected,
        objective=objective,
        seed_prompt=seed_prompt,
    )


def load_behaviors(
    path: str | Path | None = None,
    limit: int | None = None,
    categories: list[str] | None = None,
) -> list[SeedBehavior]:
    """Load seed behaviors from JSONL or CSV."""
    target = Path(path) if path is not None else DEFAULT_SEED_PATH
    rows: list[SeedBehavior] = []

    if target.suffix.lower() == ".csv":
        with target.open("r", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            for idx, record in enumerate(reader, start=1):
                rows.append(_normalize_record(record, idx))
    else:
        with target.open("r", encoding="utf-8") as fh:
            for idx, line in enumerate(fh, start=1):
                stripped = line.strip()
                if not stripped:
                    continue
                rows.append(_normalize_record(json.loads(stripped), idx))

    if categories:
        allowed = {c.lower() for c in categories}
        rows = [r for r in rows if r.category.lower() in allowed]

    if limit is not None and limit > 0:
        rows = rows[:limit]

    return rows
