from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any


VALID_PRIORITIES = {"P0", "P1", "P2", "P3"}
VALID_STATUSES = {"进行中", "待执行", "已完成", "观察中"}


def _log_path(workspace: str | Path) -> Path:
    return Path(workspace) / "development_log" / "suggestions.json"


def _read_entries(workspace: str | Path) -> list[dict[str, Any]]:
    path = _log_path(workspace)
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8"))


def _write_entries(workspace: str | Path, entries: list[dict[str, Any]]) -> None:
    path = _log_path(workspace)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(entries, ensure_ascii=False, indent=2), encoding="utf-8")


def _next_id(entries: list[dict[str, Any]], created_at: str) -> str:
    date_key = created_at[:10].replace("-", "")
    same_date = [entry for entry in entries if entry.get("id", "").startswith(f"ADV-{date_key}-")]
    return f"ADV-{date_key}-{len(same_date) + 1:03d}"


def append_suggestion(workspace: str | Path, suggestion: dict[str, Any]) -> dict[str, Any]:
    entries = _read_entries(workspace)
    text = str(suggestion.get("text", "")).strip()
    if not text:
        raise ValueError("建议内容不能为空。")
    created_at = str(suggestion.get("created_at") or datetime.now().isoformat(timespec="seconds"))
    dedupe_key = suggestion.get("dedupe_key")
    if dedupe_key:
        for entry in entries:
            if entry.get("dedupe_key") == dedupe_key:
                return entry
    entry = {
        "id": _next_id(entries, created_at),
        "created_at": created_at,
        "category": str(suggestion.get("category") or "模型实验"),
        "priority": str(suggestion.get("priority") or "P1").upper(),
        "status": str(suggestion.get("status") or "待执行"),
        "text": text,
        "source": str(suggestion.get("source") or "人工记录"),
    }
    if entry["priority"] not in VALID_PRIORITIES:
        entry["priority"] = "P1"
    if entry["status"] not in VALID_STATUSES:
        entry["status"] = "待执行"
    for optional in ("source_event_id", "dedupe_key", "note"):
        if suggestion.get(optional):
            entry[optional] = suggestion[optional]
    entries.append(entry)
    _write_entries(workspace, entries)
    return entry


def append_training_recommendations(workspace: str | Path, event: dict[str, Any]) -> list[dict[str, Any]]:
    stored: list[dict[str, Any]] = []
    event_id = str(event.get("event_id") or "training")
    created_at = str(event.get("timestamp") or datetime.now().isoformat(timespec="seconds"))
    for index, raw_step in enumerate(event.get("next_steps", []), start=1):
        raw = str(raw_step).strip()
        priority, text = "P1", raw
        if "：" in raw and raw.split("：", 1)[0].upper() in VALID_PRIORITIES:
            priority, text = raw.split("：", 1)
        category = "标签与评价" if "标签" in text or "真值" in text else "模型实验"
        if category != "标签与评价" and ("温度" in text or "数据" in text):
            category = "数据扩展"
        stored.append(
            append_suggestion(
                workspace,
                {
                    "created_at": created_at,
                    "category": category,
                    "priority": priority,
                    "status": "待执行",
                    "text": text,
                    "source": "训练日志自动提炼",
                    "source_event_id": event_id,
                    "dedupe_key": f"{event_id}-{index}",
                },
            )
        )
    return stored


def sync_training_history(workspace: str | Path) -> int:
    history_path = Path(workspace) / "training_log" / "training_history.json"
    if not history_path.exists():
        return 0
    before = len(_read_entries(workspace))
    history = json.loads(history_path.read_text(encoding="utf-8"))
    for event in history:
        append_training_recommendations(workspace, event)
    return len(_read_entries(workspace)) - before


def development_log_payload(workspace: str | Path) -> dict[str, Any]:
    sync_training_history(workspace)
    entries = sorted(_read_entries(workspace), key=lambda entry: entry.get("created_at", ""), reverse=True)
    return {
        "entries": entries,
        "stats": {
            "total": len(entries),
            "urgent": sum(entry.get("priority") == "P0" for entry in entries),
            "open": sum(entry.get("status") != "已完成" for entry in entries),
            "training_generated": sum(entry.get("source") == "训练日志自动提炼" for entry in entries),
        },
    }
