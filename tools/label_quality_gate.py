from __future__ import annotations

import json
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import app
from tools.development_log import append_suggestion


OUTPUT_DIR = app.ROOT_DIR / "label_quality_gate"
REQUIRED_COLUMNS = {
    "time_s",
    "current_a",
    "voltage_v",
    "soc_raw_pct",
    "soh_raw_pct",
    "cell_id",
    "cycle_index",
}


def _finite_ratio(values: pd.Series) -> float:
    numeric = pd.to_numeric(values, errors="coerce")
    if len(numeric) == 0:
        return 0.0
    return float(np.isfinite(numeric.to_numpy(dtype=float)).mean())


def _span(values: pd.Series) -> float:
    numeric = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
    finite = numeric[np.isfinite(numeric)]
    if len(finite) == 0:
        return math.nan
    return float(np.nanmax(finite) - np.nanmin(finite))


def _monotonic_score(values: np.ndarray, direction: str) -> float:
    finite = values[np.isfinite(values)]
    if len(finite) < 3:
        return 0.0
    diffs = np.diff(finite)
    tolerance = 0.15
    if direction == "decreasing":
        ok = diffs <= tolerance
    elif direction == "increasing":
        ok = diffs >= -tolerance
    else:
        ok = np.abs(diffs) <= tolerance
    return float(ok.mean()) if len(ok) else 0.0


def _infer_soh_basis(path: Path, data: pd.DataFrame) -> str:
    marker = path.name.lower()
    if "source_dataset" in data:
        marker += " " + " ".join(data["source_dataset"].dropna().astype(str).head(5)).lower()
    if "second_life_q_ref_ah" in data or "second-life" in marker or "secondlife" in marker:
        return "second_life_start"
    return "absolute_bol"


def _audit_file(path: Path, role: str) -> dict[str, Any]:
    issues: list[str] = []
    warnings: list[str] = []
    try:
        data = pd.read_csv(path, low_memory=False)
    except Exception as exc:  # pragma: no cover - defensive batch audit path
        return {
            "file": str(path),
            "name": path.name,
            "role": role,
            "decision": "reject",
            "label_grade": "REJECT",
            "issues": [f"无法读取 CSV：{exc}"],
            "warnings": [],
        }

    missing = sorted(REQUIRED_COLUMNS - set(data.columns))
    if missing:
        issues.append("缺少必需字段：" + ", ".join(missing))

    rows = int(len(data))
    if rows < 28:
        issues.append(f"采样点不足：{rows} < 28")

    metrics: dict[str, Any] = {"rows": rows}
    numeric_columns = ["time_s", "current_a", "voltage_v", "soc_raw_pct", "soh_raw_pct"]
    for column in numeric_columns:
        if column in data:
            ratio = _finite_ratio(data[column])
            metrics[f"{column}_finite_ratio"] = ratio
            if ratio < 0.98:
                issues.append(f"{column} 有效数值比例过低：{ratio:.1%}")

    if "soc_raw_pct" in data:
        soc = pd.to_numeric(data["soc_raw_pct"], errors="coerce").to_numpy(dtype=float)
        finite_soc = soc[np.isfinite(soc)]
        if len(finite_soc):
            soc_min = float(np.nanmin(finite_soc))
            soc_max = float(np.nanmax(finite_soc))
            soc_start = float(finite_soc[0])
            soc_end = float(finite_soc[-1])
            soc_span = soc_max - soc_min
            direction = "decreasing" if soc_start > soc_end else "increasing"
            monotonic = _monotonic_score(finite_soc, direction)
            metrics.update(
                {
                    "soc_min_pct": soc_min,
                    "soc_max_pct": soc_max,
                    "soc_start_pct": soc_start,
                    "soc_end_pct": soc_end,
                    "soc_span_pct": soc_span,
                    "soc_direction": direction,
                    "soc_monotonic_score": monotonic,
                }
            )
            if soc_min < -0.5 or soc_max > 100.5:
                issues.append(f"SOC 超出 0-100% 合理范围：{soc_min:.2f}-{soc_max:.2f}")
            if soc_span < 80.0:
                warnings.append(f"SOC 覆盖不足完整轨迹：span={soc_span:.1f}%")
            if monotonic < 0.95:
                warnings.append(f"SOC 单调性偏弱：{monotonic:.1%}")
        else:
            issues.append("soc_raw_pct 没有有效数值")

    if "soh_raw_pct" in data:
        soh = pd.to_numeric(data["soh_raw_pct"], errors="coerce").to_numpy(dtype=float)
        finite_soh = soh[np.isfinite(soh)]
        if len(finite_soh):
            soh_mean = float(np.nanmean(finite_soh))
            soh_span = float(np.nanmax(finite_soh) - np.nanmin(finite_soh))
            metrics.update({"soh_mean_pct": soh_mean, "soh_span_pct": soh_span})
            if soh_mean <= 0 or soh_mean > 120:
                issues.append(f"SOH 超出合理范围：mean={soh_mean:.2f}%")
            if soh_span > 0.5:
                warnings.append(f"单循环 SOH 不应明显波动：span={soh_span:.2f}%")
        else:
            issues.append("soh_raw_pct 没有有效数值")

    if "voltage_v" in data:
        voltage = pd.to_numeric(data["voltage_v"], errors="coerce").to_numpy(dtype=float)
        finite_voltage = voltage[np.isfinite(voltage)]
        if len(finite_voltage):
            v_min = float(np.nanmin(finite_voltage))
            v_max = float(np.nanmax(finite_voltage))
            metrics.update({"voltage_min_v": v_min, "voltage_max_v": v_max})
            if v_min < 1.5 or v_max > 4.4:
                issues.append(f"电压超出 LFP/Gr 宽松验收范围：{v_min:.3f}-{v_max:.3f} V")

    if "current_a" in data and "soc_raw_pct" in data and "soc_direction" in metrics:
        current = pd.to_numeric(data["current_a"], errors="coerce").to_numpy(dtype=float)
        finite_current = current[np.isfinite(current)]
        if len(finite_current):
            median_current = float(np.nanmedian(finite_current))
            metrics["median_current_a"] = median_current
            if metrics["soc_direction"] == "decreasing" and median_current > 0.02:
                issues.append("SOC 下降但电流中位数为正，疑似充放电方向错误")
            if metrics["soc_direction"] == "increasing" and median_current < -0.02:
                issues.append("SOC 上升但电流中位数为负，疑似充放电方向错误")

    if {"reference_capacity_ah", "measured_cycle_capacity_ah"}.issubset(data.columns):
        q_ref = pd.to_numeric(data["reference_capacity_ah"], errors="coerce").dropna()
        q_cycle = pd.to_numeric(data["measured_cycle_capacity_ah"], errors="coerce").dropna()
        if len(q_ref) and len(q_cycle) and float(q_ref.iloc[0]) > 0:
            ratio = float(q_cycle.iloc[0] / q_ref.iloc[0] * 100.0)
            metrics["capacity_ratio_pct"] = ratio
            if ratio < 40 or ratio > 120:
                issues.append(f"循环容量 / 参考容量比例异常：{ratio:.1f}%")

    soh_basis = data["soh_basis"].dropna().astype(str).iloc[0] if "soh_basis" in data and data["soh_basis"].notna().any() else _infer_soh_basis(path, data)
    metrics["soh_basis"] = soh_basis

    if issues:
        decision = "reject"
        label_grade = "REJECT"
    elif warnings:
        decision = "quarantine_review"
        label_grade = "B_REVIEW"
    else:
        decision = "accept"
        label_grade = "A"

    return {
        "file": str(path),
        "name": path.name,
        "role": role,
        "decision": decision,
        "label_grade": label_grade,
        "issues": issues,
        "warnings": warnings,
        "metrics": metrics,
        "suggested_use": {
            "accept": "可进入训练或正式验证，仍需保持电芯级隔离",
            "quarantine_review": "只进入人工复核池，暂不参与冠军替换",
            "reject": "拒绝进入训练、验证和预测输入池",
        }[decision],
    }


def _candidate_files() -> list[tuple[Path, str]]:
    files: list[tuple[Path, str]] = []
    for path in sorted(app.REFERENCE_LABEL_DIR.glob("*A_reference.csv")):
        files.append((path, "formal_validation"))
    train_dir = app.ROOT_DIR / "second_life_split" / "train"
    for path in sorted(train_dir.glob("*A_reference.csv")):
        files.append((path, "transfer_train"))
    return files


def _write_markdown(event: dict[str, Any], target: Path) -> None:
    lines = [
        "# 逐点 SOC / 循环 SOH 标签质量门控报告",
        "",
        f"- 生成时间：{event['generated_at']}",
        f"- 扫描文件数：{event['summary']['total_files']}",
        f"- A 级通过：{event['summary']['accepted']}",
        f"- 复核池：{event['summary']['quarantine_review']}",
        f"- 拒收：{event['summary']['rejected']}",
        "",
        "## 验收逻辑",
        "",
        "1. 必须包含 time_s、current_a、voltage_v、soc_raw_pct、soh_raw_pct、cell_id、cycle_index。",
        "2. SOC 必须在 0-100% 附近，且完整参考轨迹优先要求覆盖 80% 以上 SOC 区间。",
        "3. SOC 变化方向需要和电流方向一致，放电为 SOC 下降且电流为负，充电反之。",
        "4. 单循环 SOH 应基本恒定，循环容量 / 参考容量比例必须处于 40%-120% 宽松范围。",
        "5. 未通过硬性规则的数据禁止进入训练、验证或预测输入池；有轻微警告的数据进入人工复核池。",
        "",
        "## 结果摘要",
        "",
        "| 决策 | 数量 | 用途 |",
        "| --- | ---: | --- |",
        f"| A 级通过 | {event['summary']['accepted']} | 可用于训练或正式验证，但需保持电芯级隔离 |",
        f"| 复核池 | {event['summary']['quarantine_review']} | 暂不参与冠军替换，需人工抽检 |",
        f"| 拒收 | {event['summary']['rejected']} | 不进入训练、验证和预测输入池 |",
        "",
    ]
    if event["rejected"]:
        lines.extend(["## 拒收样本", "", "| 文件 | 原因 |", "| --- | --- |"])
        for item in event["rejected"]:
            lines.append(f"| {item['name']} | {'；'.join(item['issues'])} |")
        lines.append("")
    if event["quarantine_review"]:
        lines.extend(["## 人工复核样本", "", "| 文件 | 警告 |", "| --- | --- |"])
        for item in event["quarantine_review"][:50]:
            lines.append(f"| {item['name']} | {'；'.join(item['warnings'])} |")
        lines.append("")
    target.write_text("\n".join(lines), encoding="utf-8")


def run_quality_gate() -> dict[str, Any]:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    generated_at = datetime.now().isoformat(timespec="seconds")
    audits = [_audit_file(path, role) for path, role in _candidate_files()]
    accepted = [item for item in audits if item["decision"] == "accept"]
    quarantine = [item for item in audits if item["decision"] == "quarantine_review"]
    rejected = [item for item in audits if item["decision"] == "reject"]
    event = {
        "generated_at": generated_at,
        "method": "soc_soh_label_quality_gate_v1",
        "summary": {
            "total_files": len(audits),
            "accepted": len(accepted),
            "quarantine_review": len(quarantine),
            "rejected": len(rejected),
        },
        "accepted": accepted,
        "quarantine_review": quarantine,
        "rejected": rejected,
    }

    (OUTPUT_DIR / "label_quality_audit.json").write_text(json.dumps(event, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUTPUT_DIR / "accepted_reference_manifest.json").write_text(
        json.dumps(
            {
                "generated_at": generated_at,
                "files": [
                    {
                        "path": item["file"],
                        "name": item["name"],
                        "role": item["role"],
                        "label_grade": item["label_grade"],
                        "soh_basis": item["metrics"].get("soh_basis"),
                    }
                    for item in accepted
                ],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    rejected_rows = []
    for item in rejected:
        rejected_rows.append(
            {
                "file": item["file"],
                "name": item["name"],
                "role": item["role"],
                "issues": "；".join(item["issues"]),
                "suggested_use": item["suggested_use"],
            }
        )
    pd.DataFrame(rejected_rows, columns=["file", "name", "role", "issues", "suggested_use"]).to_csv(
        OUTPUT_DIR / "rejected_labels.csv", index=False, encoding="utf-8-sig"
    )
    _write_markdown(event, OUTPUT_DIR / "LABEL_QUALITY_GATE_REPORT.md")

    append_suggestion(
        app.ROOT_DIR,
        {
            "created_at": generated_at,
            "category": "数据治理",
            "priority": "P0",
            "status": "已完成",
            "text": (
                "已基于当前 reference_labels 与 second_life_split/train 数据建立逐点 SOC / 循环 SOH "
                f"标签质量门控：A 级通过 {len(accepted)} 个，复核 {len(quarantine)} 个，拒收 {len(rejected)} 个。"
            ),
            "source": "标签质量门控自动记录",
            "dedupe_key": "soc-soh-label-quality-gate-v1",
        },
    )
    return event


if __name__ == "__main__":
    print(json.dumps(run_quality_gate(), ensure_ascii=False, indent=2))
