from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import app
from tools.development_log import append_suggestion


OUTPUT_DIR = app.ROOT_DIR / "physical_feature_enrichment"


def _candidate_files() -> list[tuple[Path, str]]:
    files: list[tuple[Path, str]] = []
    for path in sorted(app.REFERENCE_LABEL_DIR.glob("*A_reference.csv")):
        files.append((path, "formal_validation"))
    train_dir = app.ROOT_DIR / "second_life_split" / "train"
    for path in sorted(train_dir.glob("*A_reference.csv")):
        files.append((path, "transfer_train"))
    return files


def _capacity_hint(data: pd.DataFrame) -> float | None:
    for column in ("reference_capacity_ah", "nominal_capacity_ah", "measured_cycle_capacity_ah"):
        if column in data:
            values = pd.to_numeric(data[column], errors="coerce").dropna()
            if len(values) and float(values.iloc[0]) > 0:
                return float(values.iloc[0])
    return None


def _summary(data: pd.DataFrame, path: Path, role: str) -> dict[str, Any]:
    item: dict[str, Any] = {
        "file": str(path),
        "name": path.name,
        "role": role,
        "rows": int(len(data)),
        "features": {},
    }
    for feature in app.PHYSICAL_ENHANCED_FEATURES:
        if feature not in data:
            item["features"][feature] = {"available": False}
            continue
        values = pd.to_numeric(data[feature], errors="coerce").to_numpy(dtype=float)
        finite = values[np.isfinite(values)]
        item["features"][feature] = {
            "available": True,
            "finite_ratio": float(len(finite) / len(values)) if len(values) else 0.0,
            "min": float(np.nanmin(finite)) if len(finite) else None,
            "max": float(np.nanmax(finite)) if len(finite) else None,
            "mean": float(np.nanmean(finite)) if len(finite) else None,
        }
    return item


def _write_markdown(event: dict[str, Any], target: Path) -> None:
    lines = [
        "# 物理增强特征处理报告",
        "",
        f"- 生成时间：{event['generated_at']}",
        f"- 处理文件数：{event['summary']['processed_files']}",
        f"- 总采样点：{event['summary']['total_rows']}",
        "",
        "## 已生成特征",
        "",
        "| 特征 | 来源 | 用途 |",
        "| --- | --- | --- |",
        "| dv_dt_v_per_s | voltage_v 与 time_s 差分 | 捕捉 LFP 平台区细微电压动态 |",
        "| di_dt_a_per_s | current_a 与 time_s 差分 | 识别混动脉冲电流和工况切换 |",
        "| dt_dt_c_per_s | temperature_c 与 time_s 差分 | 反映热响应和温升速率 |",
        "| dq_dv_ah_per_v | charge_ah 与 voltage_v 差分 | 辅助观察平台区容量-电压敏感度 |",
        "| abs_current_a | current_a 绝对值 | 描述电流强度，不受充放电方向影响 |",
        "| abs_power_w | power_w 绝对值 | 描述功率强度，不受能量流向影响 |",
        "",
        "## 工程说明",
        "",
        "- 当前冠军模型仍使用原始 5 个基础特征，避免破坏已保存权重的输入维度。",
        "- 本次新增列作为增强 Transformer 候选和答辩可视化使用。",
        "- dq_dv_ah_per_v 仅做轻量差分和阈值裁剪，暂不引入深度滤波。",
        "- internal_resistance_est_mohm 保持现有轻量估计，不作为本次深度优化对象。",
        "",
        "## 分组统计",
        "",
        "| 数据角色 | 文件数 |",
        "| --- | ---: |",
    ]
    for role, count in event["summary"]["role_counts"].items():
        lines.append(f"| {role} | {count} |")
    target.write_text("\n".join(lines), encoding="utf-8")


def enrich_existing_reference_files() -> dict[str, Any]:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    generated_at = datetime.now().isoformat(timespec="seconds")
    processed: list[dict[str, Any]] = []
    role_counts: dict[str, int] = {}
    total_rows = 0

    for path, role in _candidate_files():
        data = pd.read_csv(path, low_memory=False)
        enriched = app.add_physical_quantities(data, _capacity_hint(data))
        enriched.to_csv(path, index=False, encoding="utf-8-sig")
        processed.append(_summary(enriched, path, role))
        total_rows += int(len(enriched))
        role_counts[role] = role_counts.get(role, 0) + 1

    event = {
        "generated_at": generated_at,
        "method": "physical_enhanced_feature_enrichment_v1",
        "features": app.PHYSICAL_ENHANCED_FEATURES,
        "summary": {
            "processed_files": len(processed),
            "total_rows": total_rows,
            "role_counts": role_counts,
        },
        "processed": processed,
    }
    (OUTPUT_DIR / "physical_feature_enrichment_manifest.json").write_text(
        json.dumps(event, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    _write_markdown(event, OUTPUT_DIR / "PHYSICAL_FEATURE_ENRICHMENT_REPORT.md")

    append_suggestion(
        app.ROOT_DIR,
        {
            "created_at": generated_at,
            "category": "特征工程",
            "priority": "P0",
            "status": "已完成",
            "text": (
                "已基于当前 A_reference 数据批量生成物理增强特征：dv_dt_v_per_s、di_dt_a_per_s、"
                "dt_dt_c_per_s、dq_dv_ah_per_v、abs_current_a、abs_power_w；当前冠军模型输入维度保持不变，"
                "新增特征用于增强 Transformer 候选和比赛答辩可视化。"
            ),
            "source": "物理特征处理自动记录",
            "dedupe_key": "physical-enhanced-features-v1",
        },
    )
    return event


if __name__ == "__main__":
    print(json.dumps(enrich_existing_reference_files(), ensure_ascii=False, indent=2))
