"""Synchronize public project-memory sources from verified refresh metadata."""

from __future__ import annotations

import csv
import io
import re
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from zoneinfo import ZoneInfo

from .project_memory import ACTIVE_CONTEXT_FILE, MEMORY_CHANGELOG_FILE

_START = "<!-- routine-memory:start -->"
_END = "<!-- routine-memory:end -->"
_BLOCK = re.compile(r"(?ms)^" + re.escape(_START) + r"\n.*?^" + re.escape(_END) + r"$")
_SEEN_SCAN = re.compile(r"(?m)^- 最近掃描 UTC：([^\n]+)$")
_SOURCE = "例行資料檢查"
_FIELDS = ["date", "change_summary", "reason", "source"]
_STATUSES = {"success": "成功", "partial": "部分成功／使用保護", "failed": "失敗"}


def _utc_time(value: object) -> datetime:
    result = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if result.tzinfo is None:
        raise ValueError("refresh timestamp must include its timezone")
    return result.astimezone(timezone.utc)


def _atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False) as fh:
            tmp = Path(fh.name)
            fh.write(text)
        tmp.replace(path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def sync_routine_memory(
    metadata: dict,
    *,
    active_path: Path = ACTIVE_CONTEXT_FILE,
    changelog_path: Path = MEMORY_CHANGELOG_FILE,
) -> str:
    """Replace the latest checkpoint and append only changed outcomes.

    No chats, free-form error messages or external data are copied. An older
    snapshot may not overwrite a newer one. A failed refresh can be recorded
    but is never represented as fresh data.
    """
    raw_status = metadata.get("pipeline_status")
    finished = metadata.get("pipeline_finished_at_utc")
    if not isinstance(raw_status, str) or raw_status not in _STATUSES or not finished:
        return "無已完成的刷新紀錄，保留原專案記憶"
    scan = _utc_time(finished)
    active = active_path.read_text(encoding="utf-8") if active_path.exists() else "# 當前上下文\n"
    block = _BLOCK.search(active)
    if (active.count(_START), active.count(_END)) != ((1, 1) if block else (0, 0)):
        raise ValueError("invalid routine-memory block markers")
    if block:
        previous = _SEEN_SCAN.search(block.group())
        if not previous:
            raise ValueError("routine-memory block is missing its scan timestamp")
        if _utc_time(previous.group(1)) > scan:
            return "略過較舊的刷新紀錄"

    counts = []
    for key in ("success", "fallback", "failure"):
        value = metadata.get(f"pipeline_{key}_count")
        if type(value) is not int or value < 0:
            raise ValueError(f"invalid refresh count: {key}")
        counts.append(value)

    # Module identifiers are optional structured data, never arbitrary messages.
    raw_modules = metadata.get("pipeline_failed_modules")
    failed = sorted({m for m in raw_modules if isinstance(m, str) and re.fullmatch(r"[a-z][a-z0-9_]{0,63}", m)}) if isinstance(raw_modules, list) else []
    count_detail = f"成功 {counts[0]}／備援 {counts[1]}／失敗 {counts[2]}"
    reason = count_detail + ("；失敗模組：" + "、".join(failed) if failed else "")
    summary = f"例行資料刷新：{_STATUSES[raw_status]}"
    active_block = (
        f"{_START}\n\n## 最新例行資料檢查\n\n"
        f"- 最近掃描 UTC：{scan.isoformat()}\n"
        f"- 掃描結果：{_STATUSES[raw_status]}（{reason}）\n"
        "- 掃描時間是工作完成時間，不代表各來源資料日期；交易與模型設定未變更。\n"
        "- 新匯出格式須等連續三輪雲端刷新與記憶發布皆成功，再評估。\n\n"
        f"{_END}"
    )
    next_active = _BLOCK.sub(lambda _: active_block, active, count=1) if block else active.rstrip() + "\n\n" + active_block + "\n"

    history = changelog_path.read_text(encoding="utf-8") if changelog_path.exists() else ""
    reader = csv.DictReader(io.StringIO(history))
    if history and reader.fieldnames != _FIELDS:
        raise ValueError("unexpected project-memory changelog columns")
    latest = next((row for row in reversed(list(reader)) if row["source"] == _SOURCE), {})
    if (latest.get("change_summary"), latest.get("reason")) != (summary, reason):
        line = io.StringIO(newline="")
        writer = csv.DictWriter(line, fieldnames=_FIELDS, lineterminator="\n")
        if not history:
            writer.writeheader()
        writer.writerow({
            "date": scan.astimezone(ZoneInfo("Asia/Taipei")).date().isoformat(),
            "change_summary": summary, "reason": reason, "source": _SOURCE,
        })
        if history and not history.endswith("\n"):
            history += "\n"
        _atomic_text(changelog_path, history + line.getvalue())
    if active != next_active:
        _atomic_text(active_path, next_active)
    return summary
