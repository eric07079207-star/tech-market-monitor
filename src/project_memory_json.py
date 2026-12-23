"""Compact, deterministic export of already-approved project memory.

This public repository export does not read private chats or personal balances.
The regular Word publisher calls it after model processing has finished.
"""
from __future__ import annotations

import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd

from .config import CACHE_DIR
from .project_memory import MEMORY_DIR, scrub_secrets

OUTPUT_NAME = "project_memory.json"
VALID_STATES = {"success", "partial", "fallback", "failed"}
DECISION_FIELDS = ("decision_id", "date", "status", "category", "title", "decision", "reason", "impact_scope")


def _read_json(path: Path) -> dict:
    if not path.exists():
        return {}
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path.name}")
    return value


def _utc(value):
    if not isinstance(value, str):
        return None
    try:
        stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return stamp.astimezone(timezone.utc).isoformat() if stamp.tzinfo else None
    except ValueError:
        return None


def _date(value):
    stamp = pd.to_datetime(value, errors="coerce", utc=True)
    return None if pd.isna(stamp) else stamp.date().isoformat()


def _integer(value):
    return value if type(value) is int and value >= 0 else None


def _number(value):
    return value if type(value) in (int, float) and math.isfinite(value) else None


def _state(value):
    return value if isinstance(value, str) and value in VALID_STATES else None


def _source_dates(cache: Path, filename: str, group: str) -> dict:
    path = cache / filename
    if not path.exists():
        return {"available": False, "latest_observation_date": None, "by_series": {}}
    frame = pd.read_parquet(path, columns=[group, "date"])
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce", utc=True)
    frame = frame.dropna(subset=[group, "date"])
    dates = frame.groupby(group)["date"].max()
    return {
        "available": not frame.empty,
        "latest_observation_date": _date(frame["date"].max()),
        "by_series": {str(k): _date(v) for k, v in dates.items()
                      if re.fullmatch(r"[A-Za-z0-9.^=_-]{1,40}", str(k))},
    }


def _model(path: Path) -> dict:
    model = _read_json(path)
    eligible = model.get("production_eligible")
    return {
        "available": bool(model),
        "version": scrub_secrets(str(model["model_version"])) if model.get("model_version") else None,
        "input_observation_date": _date(model.get("prediction_date")),
        "inference_at_utc": _utc(model.get("last_predict_at_utc")),
        "retained_model_trained_at_utc": _utc(model.get("last_train_at_utc")),
        "retained_model_backtest_at_utc": _utc(model.get("last_backtest_at_utc")),
        "prediction_rows": _integer(model.get("prediction_rows")),
        "holdout_rows": _integer(model.get("backtest_rows")),
        "holdout_accuracy": _number(model.get("production_accuracy")),
        "baseline_accuracy": _number(model.get("production_baseline_accuracy")),
        "production_eligible": eligible if type(eligible) is bool else None,
        "challenger_promoted": model.get("last_challenger_promoted")
        if type(model.get("last_challenger_promoted")) is bool else None,
        "confidence_is_calibrated_probability": False,
    }


def _decisions(memory_dir: Path) -> dict:
    source = memory_dir / "decision_register.csv"
    result = {"implemented": [], "pending": []}
    if not source.exists():
        return result
    rows = pd.read_csv(source, dtype=str, keep_default_na=False)
    for row in rows.to_dict("records"):
        # Do not promote discussion, superseded records, or free-form chats.
        status = {"已執行": "implemented", "待執行": "pending"}.get(row.get("status"))
        if not status or row.get("superseded_by") or not re.fullmatch(r"D-\d+", row.get("decision_id", "")):
            continue
        result[status].append({field: scrub_secrets(row.get(field, "")) for field in DECISION_FIELDS})
    return result


def build_payload(cache: Path, memory_dir: Path) -> dict:
    metadata = _read_json(cache / "metadata.json")
    scan_times = metadata.get("pipeline_module_scan_utc") or {}
    module_states = metadata.get("pipeline_module_summary") or {}
    modules = {
        key: {"scan_at_utc": _utc(scan_times.get(key)), "status": _state(state)}
        for key, state in sorted(module_states.items())
        if re.fullmatch(r"[a-z][a-z0-9_]{0,63}", key)
    }
    return {
        "schema_version": 1,
        "scope": "public_repository_confirmed_project_memory",
        "sources": {"decisions": "decision_register.csv", "context": "active_context.md",
                    "changes": "memory_changelog.csv", "pipeline": "data/cache/metadata.json"},
        "pipeline": {
            "run_id": metadata.get("pipeline_run_id") if re.fullmatch(
                r"\d{8}T\d{6}\+0000", str(metadata.get("pipeline_run_id"))) else None,
            "finished_at_utc": _utc(metadata.get("pipeline_finished_at_utc")),
            "result": _state(metadata.get("pipeline_status")),
            "counts": {key: _integer(metadata.get(f"pipeline_{key}_count"))
                       for key in ("success", "fallback", "failure")},
            "modules": modules,
        },
        "observations": {
            "market_prices": _source_dates(cache, "prices.parquet", "symbol"),
            "price_quality": metadata.get("price_quality", {}),
            "macro_quality": metadata.get("macro_quality", {}),
            "market_macro": _source_dates(cache, "macro.parquet", "series"),
        },
        "models": {
            "shared_lstm": _model(cache / "lstm/lstm_status.json"),
            "tsla_specialist": _model(cache / "lstm/tsla_specialist/lstm_status.json"),
        },
        "decisions": _decisions(memory_dir),
        "interpretation": {
            "scan_success_is_not_data_freshness": True,
            "new_inference_is_not_retraining": True,
            "eligibility_is_not_trading_authorization": True,
            "missing_values_are_unknown": True,
        },
    }


def export_project_memory_json(cache: Path = CACHE_DIR, memory_dir: Path = MEMORY_DIR) -> Path:
    payload = build_payload(cache, memory_dir)
    target = memory_dir / OUTPUT_NAME
    result = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"
    memory_dir.mkdir(parents=True, exist_ok=True)
    if target.exists() and target.read_text(encoding="utf-8") == result:
        return target
    # Never replace a newer scan with an older snapshot.
    if target.exists():
        previous = _read_json(target).get("pipeline", {}).get("finished_at_utc")
        current = payload["pipeline"]["finished_at_utc"]
        prev_utc = _utc(previous)
        if prev_utc and (current is None or prev_utc > current):
            return target
    temp = None
    try:
        with NamedTemporaryFile("w", encoding="utf-8", dir=memory_dir, delete=False) as file:
            temp = Path(file.name)
            file.write(result)
        temp.replace(target)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)
    return target
