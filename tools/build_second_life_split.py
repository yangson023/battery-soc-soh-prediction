from __future__ import annotations

import json
import re
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import app
from tools.development_log import append_suggestion


DATA_ROOT = Path(r"C:\Users\Lenovo\Desktop\battery_dataset_collection")
ZIP_PATHS = [
    DATA_ROOT / "Batch 1 Part 1.zip",
    DATA_ROOT / "Batch 1 Part 2.zip",
    DATA_ROOT / "Batch 1 Part 3.zip",
    DATA_ROOT / "Batch 2 Part 1.zip",
    DATA_ROOT / "Batch 2 Part 2.zip",
    DATA_ROOT / "Batch 2 Part 3.zip",
]
OUTPUT_ROOT = app.ROOT_DIR / "second_life_split"
TRAIN_DIR = OUTPUT_ROOT / "train"
VALIDATION_DIR = app.REFERENCE_LABEL_DIR
MANIFEST_PATH = OUTPUT_ROOT / "second_life_split_manifest.json"

VALIDATION_CELLS = ("G1C1", "G11C1", "G16C2", "G17C2", "G18C2")
TRAIN_CELLS = (
    "G3C1",
    "G5C1",
    "G6C1",
    "G8C1",
    "G13C1",
    "G15C1",
    "G16C1",
    "G16C3",
    "G17C1",
    "G17C3",
    "G18C1",
    "G18C3",
)
USECOLS = [
    "State",
    "Cycle",
    "Steps",
    "Current(A)",
    "Voltage(V)",
    "Capacity(Ah)",
    "Relative Time(h:min:s.ms)",
    "Phase",
]


def _time_to_seconds(value: Any) -> float:
    text = str(value)
    if "." in text:
        base, frac = text.split(".", 1)
        frac_value = float("0." + re.sub(r"\D", "", frac))
    else:
        base, frac_value = text, 0.0
    parts = [float(part) for part in base.split(":")]
    while len(parts) < 3:
        parts.insert(0, 0.0)
    hours, minutes, seconds = parts[-3], parts[-2], parts[-1]
    return hours * 3600.0 + minutes * 60.0 + seconds + frac_value


def _valid_zips() -> list[Path]:
    return [path for path in ZIP_PATHS if path.exists() and path.stat().st_size > 0]


def inventory() -> dict[str, dict[str, Any]]:
    found: dict[str, dict[str, Any]] = {}
    for zip_path in _valid_zips():
        with zipfile.ZipFile(zip_path) as bundle:
            for info in bundle.infolist():
                match = re.search(r"/(G\d+C\d+)/cycling\s+(\d+)\.csv$", info.filename)
                if not match or "/._" in info.filename or info.filename.startswith("__MACOSX/"):
                    continue
                cell, cycle_file = match.group(1), int(match.group(2))
                item = found.setdefault(cell, {"zip_path": str(zip_path), "files": {}})
                item["files"][cycle_file] = info.filename
    return found


def _read_cycle(cell: str, cycle_file: int, inv: dict[str, dict[str, Any]]) -> pd.DataFrame:
    meta = inv[cell]
    with zipfile.ZipFile(meta["zip_path"]) as bundle:
        with bundle.open(meta["files"][cycle_file]) as handle:
            return pd.read_csv(handle, usecols=USECOLS)


def _best_discharge_segment(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    raw = raw[raw["State"].astype(str).eq("CC DChg")].copy()
    if raw.empty:
        raise ValueError("未找到 CC DChg 放电段。")
    grouped = []
    for step, segment in raw.groupby("Steps"):
        capacity = segment["Capacity(Ah)"].to_numpy(dtype=float)
        grouped.append(
            {
                "step": int(step),
                "rows": int(len(segment)),
                "capacity_ah": float(np.nanmax(capacity) - np.nanmin(capacity)),
            }
        )
    best = max(grouped, key=lambda item: item["capacity_ah"])
    segment = raw[raw["Steps"].astype(int).eq(best["step"])].copy()
    segment = segment.sort_values("Relative Time(h:min:s.ms)")
    time = segment["Relative Time(h:min:s.ms)"].map(_time_to_seconds).to_numpy(dtype=float)
    time = time - float(time[0])
    output = pd.DataFrame(
        {
            "time_s": time,
            "current_a": segment["Current(A)"].to_numpy(dtype=float),
            "voltage_v": segment["Voltage(V)"].to_numpy(dtype=float),
            "temperature_c": np.full(len(segment), 25.0),
            "charge_ah": segment["Capacity(Ah)"].to_numpy(dtype=float),
        }
    )
    return output, best


def _cycle_selection(cycles: list[int], include_mid: bool) -> list[int]:
    first, last = min(cycles), max(cycles)
    selected = [first]
    if include_mid and last - first >= 4:
        selected.append(cycles[len(cycles) // 2])
    selected.append(last)
    return sorted(set(selected))


def _build_for_cell(
    cell: str,
    role: str,
    inv: dict[str, dict[str, Any]],
    *,
    include_mid: bool = False,
) -> list[dict[str, Any]]:
    outputs: list[dict[str, Any]] = []
    cycles = sorted(inv[cell]["files"])
    q_bol_trace, q_bol_step = _best_discharge_segment(_read_cycle(cell, min(cycles), inv))
    q_bol = float(q_bol_trace["charge_ah"].max() - q_bol_trace["charge_ah"].min())
    target_cycles = _cycle_selection(cycles, include_mid=include_mid)
    for cycle_file in target_cycles:
        trace, step_info = _best_discharge_segment(_read_cycle(cell, cycle_file, inv))
        source_name = f"SecondLife_{cell}_cycling{cycle_file:03d}_CC_DChg.csv"
        labeled, audit = app.generate_reference_labels(
            trace,
            source_name=source_name,
            bol_capacity_ah=q_bol,
            cycle_index=f"cycling_{cycle_file:03d}",
            complete_reference_confirmed=True,
        )
        labeled["source_dataset"] = "UConn-MathWorks LFP/Gr Second-Life Battery Aging Dataset"
        labeled["split_role"] = role
        labeled["original_cell_id"] = cell
        labeled["original_cycle_file"] = int(cycle_file)
        labeled["original_step_number"] = int(step_info["step"])
        labeled["second_life_q_ref_ah"] = q_bol
        if role == "validation":
            output_dir = VALIDATION_DIR
            name_prefix = "validation_mathworks_secondlife"
        else:
            output_dir = TRAIN_DIR
            name_prefix = "train_mathworks_secondlife"
        output_dir.mkdir(parents=True, exist_ok=True)
        output_name = f"{name_prefix}_{cell}_cycling{cycle_file:03d}_A_reference.csv"
        output_path = output_dir / output_name
        labeled.to_csv(output_path, index=False, encoding="utf-8-sig")
        outputs.append(
            {
                **audit,
                "cell_id": cell,
                "role": role,
                "zip_path": inv[cell]["zip_path"],
                "cycle_file": int(cycle_file),
                "step": int(step_info["step"]),
                "q_second_life_ref_ah": q_bol,
                "q_ref_step": int(q_bol_step["step"]),
                "output_name": output_name,
                "output_path": str(output_path),
            }
        )
    return outputs


def build_split() -> dict[str, Any]:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    inv = inventory()
    missing = [cell for cell in (*VALIDATION_CELLS, *TRAIN_CELLS) if cell not in inv]
    if missing:
        raise FileNotFoundError("缺少指定电芯：" + ", ".join(missing))
    validation = []
    for cell in VALIDATION_CELLS:
        # 仅取末期 cycling 文件做 A 级验证，整节电芯不进入训练。
        cycles = sorted(inv[cell]["files"])
        q_bol_trace, _ = _best_discharge_segment(_read_cycle(cell, min(cycles), inv))
        q_bol = float(q_bol_trace["charge_ah"].max() - q_bol_trace["charge_ah"].min())
        last_cycle = max(cycles)
        trace, step_info = _best_discharge_segment(_read_cycle(cell, last_cycle, inv))
        source_name = f"SecondLife_{cell}_cycling{last_cycle:03d}_CC_DChg.csv"
        labeled, audit = app.generate_reference_labels(
            trace,
            source_name=source_name,
            bol_capacity_ah=q_bol,
            cycle_index=f"cycling_{last_cycle:03d}",
            complete_reference_confirmed=True,
        )
        labeled["source_dataset"] = "UConn-MathWorks LFP/Gr Second-Life Battery Aging Dataset"
        labeled["split_role"] = "validation"
        labeled["original_cell_id"] = cell
        labeled["original_cycle_file"] = int(last_cycle)
        labeled["original_step_number"] = int(step_info["step"])
        labeled["second_life_q_ref_ah"] = q_bol
        VALIDATION_DIR.mkdir(parents=True, exist_ok=True)
        output_name = f"validation_mathworks_secondlife_{cell}_cycling{last_cycle:03d}_A_reference.csv"
        output_path = VALIDATION_DIR / output_name
        labeled.to_csv(output_path, index=False, encoding="utf-8-sig")
        validation.append(
            {
                **audit,
                "cell_id": cell,
                "role": "validation",
                "zip_path": inv[cell]["zip_path"],
                "cycle_file": int(last_cycle),
                "step": int(step_info["step"]),
                "q_second_life_ref_ah": q_bol,
                "output_name": output_name,
                "output_path": str(output_path),
            }
        )
    train = []
    for cell in TRAIN_CELLS:
        train.extend(_build_for_cell(cell, "train", inv, include_mid=True))
    manifest = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "source": "UConn-MathWorks LFP/Gr Second-Life Battery Aging Dataset",
        "split_policy": {
            "principle": "按整节电芯划分，验证电芯完全不进入训练，避免 cell-level leakage。",
            "validation_cells": list(VALIDATION_CELLS),
            "train_cells": list(TRAIN_CELLS),
            "included_zip": "Batch 2 Part 3.zip was re-supplied and included in this split.",
            "soh_definition": "SOH is relative to the first available second-life full CC DChg capacity for each cell.",
        },
        "validation": validation,
        "train": train,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    append_suggestion(
        app.ROOT_DIR,
        {
            "created_at": manifest["generated_at"],
            "category": "数据治理",
            "priority": "P0",
            "status": "已完成",
            "text": "已将 UConn-MathWorks second-life 数据按整节电芯划分为训练补充与 A 级验证候选，避免同一电芯泄漏。",
            "source": "当前迭代完成",
            "dedupe_key": "mathworks-second-life-split-complete",
        },
    )
    append_suggestion(
        app.ROOT_DIR,
        {
            "created_at": manifest["generated_at"],
            "category": "模型实验",
            "priority": "P0",
            "status": "待执行",
            "text": "使用 second-life 训练补充数据进行迁移校准，再在 UConn-ISU-ILCC 与 MathWorks 双 A 级验证集上重新评估。",
            "source": "划分后建议",
            "dedupe_key": "mathworks-second-life-transfer-calibration",
        },
    )
    return manifest


if __name__ == "__main__":
    print(json.dumps(build_split(), ensure_ascii=False, indent=2))
