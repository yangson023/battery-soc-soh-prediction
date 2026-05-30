from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import app
from tools.development_log import append_suggestion
from tools.second_life_transfer_calibration import (
    MATHWORKS_VALIDATION_GLOB,
    UCONN_VALIDATION,
    _apply_transfer,
    _load_champion,
    _old_adjusted_predictions,
)


OUTPUT_DIR = app.ROOT_DIR / "transfer_calibration" / "segmented_analysis"
FIGURE_DIR = OUTPUT_DIR / "figures"
RECORD_DIR = OUTPUT_DIR / "records"
REPORT_PATH = OUTPUT_DIR / "SEGMENTED_PROMOTION_REVIEW.md"
TRANSFER_METADATA_PATH = Path(
    os.environ.get(
        "TRANSFER_METADATA_PATH",
        str(app.MODEL_DIR / "champion_lstm_transformer_transfer_secondlife_metadata.json"),
    )
)

SOC_BINS = [
    ("0-20%", 0.0, 20.0),
    ("20-40%", 20.0, 40.0),
    ("40-60%", 40.0, 60.0),
    ("60-80%", 60.0, 80.0),
    ("80-100%", 80.0, 100.000001),
]
SOH_BINS = [
    ("<50%", -1e-9, 50.0),
    ("50-60%", 50.0, 60.0),
    ("60-70%", 60.0, 70.0),
    ("70-80%", 70.0, 80.0),
    ("80-90%", 80.0, 90.0),
    ("90-100%", 90.0, 100.000001),
    (">100%", 100.0, 120.000001),
]


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        Path("C:/Windows/Fonts/msyhbd.ttc" if bold else "C:/Windows/Fonts/msyh.ttc"),
        Path("C:/Windows/Fonts/simhei.ttf"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return ImageFont.truetype(str(candidate), size=size)
    return ImageFont.load_default()


def _metrics(actual: np.ndarray, pred: np.ndarray) -> dict[str, float | int | None]:
    mask = np.isfinite(actual) & np.isfinite(pred)
    if not np.any(mask):
        return {"count": 0, "mae": None, "rmse": None}
    err = pred[mask] - actual[mask]
    return {
        "count": int(np.sum(mask)),
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err**2))),
    }


def _value(value: float | int | None) -> float | None:
    return float(value) if value is not None else None


def _fmt(value: float | int | None, digits: int = 3) -> str:
    return "--" if value is None else f"{float(value):.{digits}f}"


def _score(soc_rmse: float | None, soh_rmse: float | None) -> float | None:
    values = [v for v in (soc_rmse, soh_rmse) if v is not None and np.isfinite(v)]
    return float(np.mean(values)) if values else None


def _load_transfer_layer() -> dict[str, dict[str, float]]:
    if not TRANSFER_METADATA_PATH.exists():
        raise FileNotFoundError("Missing transfer candidate metadata. Run second_life_transfer_calibration first.")
    metadata = json.loads(TRANSFER_METADATA_PATH.read_text(encoding="utf-8"))
    return metadata["transfer_layer"]


def _validation_files() -> list[Path]:
    uconn = [path for path in UCONN_VALIDATION if path.exists()]
    mathworks = sorted(app.ROOT_DIR.glob(MATHWORKS_VALIDATION_GLOB))
    if len(uconn) != len(UCONN_VALIDATION) or not mathworks:
        raise FileNotFoundError("A-grade validation files are incomplete.")
    return uconn + mathworks


def _predictions() -> dict[str, Any]:
    files = _validation_files()
    records = app.load_records([str(path) for path in files])
    x, y, names = app.make_windows(records)
    model = _load_champion()
    transfer = _load_transfer_layer()
    old_pred = _old_adjusted_predictions(model, x)
    candidate_pred = _apply_transfer(old_pred, transfer)
    return {
        "files": files,
        "records": records,
        "x": x,
        "y": y,
        "names": names,
        "old_pred": old_pred,
        "candidate_pred": candidate_pred,
        "transfer_layer": transfer,
    }


def _segment_table(
    true_values: np.ndarray,
    old_values: np.ndarray,
    candidate_values: np.ndarray,
    bins: list[tuple[str, float, float]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for label, low, high in bins:
        mask = (true_values >= low) & (true_values < high)
        old = _metrics(true_values[mask], old_values[mask])
        candidate = _metrics(true_values[mask], candidate_values[mask])
        old_rmse = _value(old["rmse"])
        candidate_rmse = _value(candidate["rmse"])
        improvement_pct = (
            (old_rmse - candidate_rmse) / old_rmse * 100.0
            if old_rmse is not None and candidate_rmse is not None and old_rmse > 1e-12
            else None
        )
        rows.append(
            {
                "segment": label,
                "count": int(np.sum(mask)),
                "old_mae": old["mae"],
                "candidate_mae": candidate["mae"],
                "old_rmse": old["rmse"],
                "candidate_rmse": candidate["rmse"],
                "rmse_improvement_pct": improvement_pct,
            }
        )
    return rows


def _overall_metrics(y: np.ndarray, old_pred: np.ndarray, candidate_pred: np.ndarray) -> dict[str, Any]:
    old_soc = _metrics(y[:, 0] * 100.0, old_pred[:, 0] * 100.0)
    new_soc = _metrics(y[:, 0] * 100.0, candidate_pred[:, 0] * 100.0)
    old_soh = _metrics(y[:, 1] * 100.0, old_pred[:, 1] * 100.0)
    new_soh = _metrics(y[:, 1] * 100.0, candidate_pred[:, 1] * 100.0)
    old_score = _score(_value(old_soc["rmse"]), _value(old_soh["rmse"]))
    new_score = _score(_value(new_soc["rmse"]), _value(new_soh["rmse"]))
    return {
        "old": {"soc": old_soc, "soh": old_soh, "score": old_score},
        "candidate": {"soc": new_soc, "soh": new_soh, "score": new_score},
        "score_improvement_pct": (
            (old_score - new_score) / old_score * 100.0
            if old_score is not None and new_score is not None and old_score > 1e-12
            else None
        ),
    }


def _criteria(overall: dict[str, Any], soc_segments: list[dict[str, Any]], soh_segments: list[dict[str, Any]]) -> dict[str, Any]:
    score_ok = (overall["score_improvement_pct"] or 0.0) >= 10.0
    soc_mae_delta = (_value(overall["candidate"]["soc"]["mae"]) or 0.0) - (_value(overall["old"]["soc"]["mae"]) or 0.0)
    soh_mae_delta = (_value(overall["candidate"]["soh"]["mae"]) or 0.0) - (_value(overall["old"]["soh"]["mae"]) or 0.0)
    plateau = [row for row in soc_segments if row["segment"] in {"20-40%", "40-60%", "60-80%"} and row["count"] > 0]
    plateau_worse = [
        row
        for row in plateau
        if _value(row["candidate_rmse"]) is not None
        and _value(row["old_rmse"]) is not None
        and float(row["candidate_rmse"]) > float(row["old_rmse"]) + 0.5
    ]
    soh_core = [row for row in soh_segments if row["segment"] in {"50-60%", "70-80%"} and row["count"] > 0]
    soh_improved = [
        row
        for row in soh_core
        if _value(row["candidate_rmse"]) is not None
        and _value(row["old_rmse"]) is not None
        and float(row["candidate_rmse"]) < float(row["old_rmse"])
    ]
    passed = score_ok and soc_mae_delta <= 2.0 and soh_mae_delta <= 0.0 and not plateau_worse and len(soh_improved) == len(soh_core)
    return {
        "score_improvement_at_least_10pct": score_ok,
        "soc_mae_delta": soc_mae_delta,
        "soh_mae_delta": soh_mae_delta,
        "plateau_worse_segments": [row["segment"] for row in plateau_worse],
        "soh_core_improved_segments": [row["segment"] for row in soh_improved],
        "passed": passed,
        "decision": "建议正式晋级为新冠军" if passed else "继续保留候选，暂不替换冠军",
    }


def _bar_chart(
    title: str,
    subtitle: str,
    rows: list[dict[str, Any]],
    metric_name: str,
    target: Path,
) -> None:
    image = Image.new("RGB", (1900, 1120), "#F7FBFA")
    draw = ImageDraw.Draw(image)
    navy, coral, teal, muted, grid = "#132E3A", "#EF6C57", "#109179", "#5D7176", "#D7E8E4"
    draw.rectangle((0, 0, 1900, 128), fill=navy)
    draw.text((68, 36), title, font=_font(38, True), fill="white")
    draw.text((70, 148), subtitle, font=_font(23), fill=muted)
    values = []
    for row in rows:
        for key in ("old_rmse", "candidate_rmse"):
            if row[key] is not None:
                values.append(float(row[key]))
    ceiling = max(values + [1.0]) * 1.22
    x0, y0, x1, y1 = 150, 300, 1740, 780
    for index in range(6):
        y = y1 - int((y1 - y0) * index / 5)
        draw.line((x0, y, x1, y), fill=grid, width=2)
        draw.text((75, y - 13), f"{ceiling * index / 5:.1f}", font=_font(18), fill=muted)
    group_w = (x1 - x0) / len(rows)
    for group, row in enumerate(rows):
        gx = x0 + int(group_w * group + group_w * 0.18)
        for offset, (key, color, label) in enumerate((("old_rmse", coral, "旧冠军"), ("candidate_rmse", teal, "候选"))):
            value = row[key]
            if value is None:
                continue
            height = int(float(value) / ceiling * (y1 - y0))
            bx = gx + offset * 66
            draw.rounded_rectangle((bx, y1 - height, bx + 48, y1), 8, fill=color)
            draw.text((bx - 8, y1 - height - 30), f"{float(value):.1f}", font=_font(16, True), fill=navy)
            draw.text((bx - 8, y1 + 16), label, font=_font(14), fill=muted)
        draw.text((gx - 8, y1 + 55), row["segment"], font=_font(17, True), fill=navy)
        draw.text((gx - 4, y1 + 85), f"n={row['count']}", font=_font(15), fill=muted)
        improvement = row["rmse_improvement_pct"]
        if improvement is not None:
            color = teal if improvement >= 0 else coral
            text = f"{improvement:+.1f}%"
            draw.text((gx - 4, y1 + 112), text, font=_font(15, True), fill=color)
    draw.rectangle((1280, 182, 1310, 212), fill=coral)
    draw.text((1320, 180), "旧冠军 RMSE", font=_font(18), fill=muted)
    draw.rectangle((1480, 182, 1510, 212), fill=teal)
    draw.text((1520, 180), "迁移候选 RMSE", font=_font(18), fill=muted)
    draw.rounded_rectangle((95, 905, 1805, 1025), 14, fill="#EAF6F2")
    draw.text((130, 932), metric_name, font=_font(24, True), fill=navy)
    draw.text((130, 972), "判读：候选在关键分段不恶化，才允许替换冠军；否则只保留为候选继续调参。", font=_font(21), fill=muted)
    target.parent.mkdir(parents=True, exist_ok=True)
    image.save(target)


def _markdown(event: dict[str, Any], target: Path) -> None:
    lines = [
        "# 候选模型分段误差晋级审核",
        "",
        f"- 事件编号：{event['event_id']}",
        f"- 时间：{event['timestamp']}",
        f"- 验证窗口：{event['window_count']}",
        f"- 决策：{event['criteria']['decision']}",
        "",
        "## 总体指标",
        "",
        "| 模型 | SOC MAE | SOC RMSE | SOH MAE | SOH RMSE | 综合 RMSE |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key, label in (("old", "旧冠军"), ("candidate", "迁移候选")):
        item = event["overall"][key]
        lines.append(
            f"| {label} | {_fmt(item['soc']['mae'])}% | {_fmt(item['soc']['rmse'])}% | "
            f"{_fmt(item['soh']['mae'])}% | {_fmt(item['soh']['rmse'])}% | {_fmt(item['score'])} |"
        )
    lines.extend(
        [
            "",
            f"综合 RMSE 改善：{_fmt(event['overall']['score_improvement_pct'], 1)}%",
            "",
            "## SOC 分段误差",
            "",
            "| SOC 区间 | 窗口数 | 旧冠军 MAE | 候选 MAE | 旧冠军 RMSE | 候选 RMSE | RMSE 改善 |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in event["soc_segments"]:
        lines.append(
            f"| {row['segment']} | {row['count']} | {_fmt(row['old_mae'])}% | {_fmt(row['candidate_mae'])}% | "
            f"{_fmt(row['old_rmse'])}% | {_fmt(row['candidate_rmse'])}% | {_fmt(row['rmse_improvement_pct'], 1)}% |"
        )
    lines.extend(
        [
            "",
            "## SOH 分段误差",
            "",
            "| SOH 区间 | 窗口数 | 旧冠军 MAE | 候选 MAE | 旧冠军 RMSE | 候选 RMSE | RMSE 改善 |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in event["soh_segments"]:
        lines.append(
            f"| {row['segment']} | {row['count']} | {_fmt(row['old_mae'])}% | {_fmt(row['candidate_mae'])}% | "
            f"{_fmt(row['old_rmse'])}% | {_fmt(row['candidate_rmse'])}% | {_fmt(row['rmse_improvement_pct'], 1)}% |"
        )
    lines.extend(["", "## 审核规则", ""])
    for key, value in event["criteria"].items():
        if key != "decision":
            lines.append(f"- `{key}`: {value}")
    lines.extend(["", "## 结论", "", event["interpretation"], ""])
    target.write_text("\n".join(lines), encoding="utf-8")


def run_segmented_analysis() -> dict[str, Any]:
    for directory in (OUTPUT_DIR, FIGURE_DIR, RECORD_DIR):
        directory.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().isoformat(timespec="seconds")
    history_path = OUTPUT_DIR / "segmented_analysis_history.json"
    history = json.loads(history_path.read_text(encoding="utf-8")) if history_path.exists() else []
    event_id = f"SEG-{timestamp[:10].replace('-', '')}-{len(history) + 1:03d}"
    bundle = _predictions()
    y = bundle["y"]
    old_pred = bundle["old_pred"]
    candidate_pred = bundle["candidate_pred"]
    soc_segments = _segment_table(y[:, 0] * 100.0, old_pred[:, 0] * 100.0, candidate_pred[:, 0] * 100.0, SOC_BINS)
    soh_segments = _segment_table(y[:, 1] * 100.0, old_pred[:, 1] * 100.0, candidate_pred[:, 1] * 100.0, SOH_BINS)
    overall = _overall_metrics(y, old_pred, candidate_pred)
    criteria = _criteria(overall, soc_segments, soh_segments)
    interpretation = (
        "分段审核通过：候选模型在综合指标、LFP 平台区 SOC 和核心 SOH 衰减区均未出现不可接受恶化，可进入正式冠军替换步骤。"
        if criteria["passed"]
        else "分段审核未完全通过：候选模型仍应保留为候选，继续检查局部分段或数据源差异后再替换冠军。"
    )
    event = {
        "event_id": event_id,
        "timestamp": timestamp,
        "candidate_metadata": str(TRANSFER_METADATA_PATH),
        "validation_files": [path.name for path in bundle["files"]],
        "window_count": int(len(bundle["names"])),
        "transfer_layer": bundle["transfer_layer"],
        "overall": overall,
        "soc_segments": soc_segments,
        "soh_segments": soh_segments,
        "criteria": criteria,
        "interpretation": interpretation,
    }
    soc_chart = FIGURE_DIR / f"{event_id}_soc_segment_rmse.png"
    soh_chart = FIGURE_DIR / f"{event_id}_soh_segment_rmse.png"
    _bar_chart(
        "SOC 分段误差晋级审核",
        "按真实 SOC 标签分段；重点观察 20%-80% LFP 平台区",
        soc_segments,
        "SOC 平台区判断：20%-80% 不应出现明显 RMSE 恶化。",
        soc_chart,
    )
    _bar_chart(
        "SOH 分段误差晋级审核",
        "按真实 SOH 标签分段；重点观察 50%-60% 与 70%-80% 衰减段",
        soh_segments,
        "SOH 衰减段判断：核心区间应优于旧冠军，避免只靠平均值变好。",
        soh_chart,
    )
    event["figures"] = [str(soc_chart), str(soh_chart)]
    record_path = RECORD_DIR / f"{event_id}.json"
    event["record_path"] = str(record_path)
    event["report_path"] = str(REPORT_PATH)
    record_path.write_text(json.dumps(event, ensure_ascii=False, indent=2), encoding="utf-8")
    _markdown(event, REPORT_PATH)
    history.append(event)
    history_path.write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
    append_suggestion(
        app.ROOT_DIR,
        {
            "created_at": timestamp,
            "category": "模型实验",
            "priority": "P0",
            "status": "已完成",
            "text": f"完成迁移候选模型分 SOC/SOH 区间晋级审核：{criteria['decision']}，记录为 {event_id}。",
            "source": "分段误差审核自动记录",
            "dedupe_key": event_id,
        },
    )
    return event


if __name__ == "__main__":
    print(json.dumps(run_segmented_analysis(), ensure_ascii=False, indent=2))
