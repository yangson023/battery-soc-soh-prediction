from __future__ import annotations

import json
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import app


ZIP_PATH = Path(r"C:\Users\Lenovo\Desktop\battery_dataset_collection\rpt_data.zip")
OUTPUT_DIR = app.REFERENCE_LABEL_DIR
CELLS = ("02", "03")
USECOLS = [
    "RPT Number",
    "Step Number",
    "State",
    "Time (s)",
    "Voltage (V)",
    "Current (A)",
    "Capacity (Ah)",
    "Num Cycles",
]


def _cell_files(bundle: zipfile.ZipFile, cell_id: str) -> list[str]:
    prefix = f"rpt_data/rpt_cell_{cell_id}_"
    return [info.filename for info in bundle.infolist() if info.filename.startswith(prefix)]


def _summarize_cell(bundle: zipfile.ZipFile, cell_id: str) -> list[dict[str, Any]]:
    stats: dict[tuple[int, int], dict[str, Any]] = {}
    for name in _cell_files(bundle, cell_id):
        with bundle.open(name) as fh:
            for chunk in pd.read_csv(fh, usecols=USECOLS, chunksize=240_000):
                chunk = chunk[chunk["State"].eq("CC DChg")].copy()
                if chunk.empty:
                    continue
                grouped = chunk.groupby(["RPT Number", "Step Number"], dropna=False).agg(
                    rows=("Capacity (Ah)", "size"),
                    cap_min=("Capacity (Ah)", "min"),
                    cap_max=("Capacity (Ah)", "max"),
                    t_min=("Time (s)", "min"),
                    t_max=("Time (s)", "max"),
                    current_sum=("Current (A)", "sum"),
                    v_min=("Voltage (V)", "min"),
                    v_max=("Voltage (V)", "max"),
                    cycles=("Num Cycles", "max"),
                )
                for (rpt, step), row in grouped.iterrows():
                    key = (int(rpt), int(step))
                    item = stats.setdefault(
                        key,
                        {
                            "rpt": int(rpt),
                            "step": int(step),
                            "rows": 0,
                            "cap_min": float("inf"),
                            "cap_max": float("-inf"),
                            "t_min": float("inf"),
                            "t_max": float("-inf"),
                            "current_sum": 0.0,
                            "v_min": float("inf"),
                            "v_max": float("-inf"),
                            "cycles": None,
                        },
                    )
                    rows = int(row["rows"])
                    item["rows"] += rows
                    item["cap_min"] = min(item["cap_min"], float(row["cap_min"]))
                    item["cap_max"] = max(item["cap_max"], float(row["cap_max"]))
                    item["t_min"] = min(item["t_min"], float(row["t_min"]))
                    item["t_max"] = max(item["t_max"], float(row["t_max"]))
                    item["current_sum"] += float(row["current_sum"])
                    item["v_min"] = min(item["v_min"], float(row["v_min"]))
                    item["v_max"] = max(item["v_max"], float(row["v_max"]))
                    item["cycles"] = float(row["cycles"]) if pd.notna(row["cycles"]) else item["cycles"]
    summary = []
    for item in stats.values():
        item = dict(item)
        item["capacity_ah"] = item["cap_max"] - item["cap_min"]
        item["current_mean_a"] = item["current_sum"] / max(1, item["rows"])
        item["duration_s"] = item["t_max"] - item["t_min"]
        summary.append(item)
    best_by_rpt = []
    for rpt in sorted({item["rpt"] for item in summary}):
        candidates = [item for item in summary if item["rpt"] == rpt]
        best_by_rpt.append(max(candidates, key=lambda item: item["capacity_ah"]))
    return best_by_rpt


def _extract_step(bundle: zipfile.ZipFile, cell_id: str, rpt: int, step: int) -> pd.DataFrame:
    chunks: list[pd.DataFrame] = []
    for name in _cell_files(bundle, cell_id):
        with bundle.open(name) as fh:
            for chunk in pd.read_csv(fh, usecols=USECOLS, chunksize=240_000):
                mask = (
                    chunk["State"].eq("CC DChg")
                    & chunk["RPT Number"].astype(int).eq(rpt)
                    & chunk["Step Number"].astype(int).eq(step)
                )
                if mask.any():
                    chunks.append(chunk.loc[mask].copy())
    if not chunks:
        raise ValueError(f"cell {cell_id} RPT {rpt} step {step} not found.")
    raw = pd.concat(chunks, ignore_index=True).sort_values("Time (s)")
    time = raw["Time (s)"].to_numpy(dtype=float)
    time = time - float(time[0])
    return pd.DataFrame(
        {
            "time_s": time,
            "current_a": raw["Current (A)"].to_numpy(dtype=float),
            "voltage_v": raw["Voltage (V)"].to_numpy(dtype=float),
            "temperature_c": np.full(len(raw), 25.0),
            "charge_ah": raw["Capacity (Ah)"].to_numpy(dtype=float),
        }
    )


def build_validation_set(zip_path: Path = ZIP_PATH, cells: tuple[str, ...] = CELLS) -> dict[str, Any]:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    generated_at = datetime.now().isoformat(timespec="seconds")
    results: list[dict[str, Any]] = []
    with zipfile.ZipFile(zip_path) as bundle:
        for cell_id in cells:
            summary = _summarize_cell(bundle, cell_id)
            if not summary:
                raise ValueError(f"cell {cell_id} has no CC DChg RPT segment.")
            bol_row = next((item for item in summary if item["rpt"] == 0), summary[0])
            q_bol = float(bol_row["capacity_ah"])
            candidates = [
                item
                for item in summary
                if item["rpt"] != bol_row["rpt"] and 0.5 <= item["capacity_ah"] / q_bol <= 1.2
            ]
            target = max(candidates, key=lambda item: item["rpt"])
            trace = _extract_step(bundle, cell_id, int(target["rpt"]), int(target["step"]))
            source_name = f"UConn_ISU_ILCC_cell_{cell_id}_RPT{int(target['rpt']):03d}_CC_DChg.csv"
            labeled, audit = app.generate_reference_labels(
                trace,
                source_name=source_name,
                bol_capacity_ah=q_bol,
                cycle_index=f"RPT_{int(target['rpt']):03d}",
                complete_reference_confirmed=True,
            )
            labeled["source_dataset"] = "UConn-ISU-ILCC LFP/Gr Battery Aging Dataset"
            labeled["original_cell_id"] = f"cell_{cell_id}"
            labeled["original_rpt_number"] = int(target["rpt"])
            labeled["original_step_number"] = int(target["step"])
            labeled["original_num_cycles"] = target["cycles"]
            labeled["rpt_temperature_assumption_c"] = 25.0
            output_name = f"validation_uconn_isu_ilcc_cell_{cell_id}_rpt{int(target['rpt']):03d}_A_reference.csv"
            output_path = OUTPUT_DIR / output_name
            labeled.to_csv(output_path, index=False, encoding="utf-8-sig")
            results.append(
                {
                    **audit,
                    "cell_id": f"cell_{cell_id}",
                    "q_bol_ah": q_bol,
                    "source_dataset": "UConn-ISU-ILCC LFP/Gr Battery Aging Dataset",
                    "validation_policy": "independent cell held out from model training",
                    "selected_rpt_number": int(target["rpt"]),
                    "selected_step_number": int(target["step"]),
                    "num_cycles": target["cycles"],
                    "output_name": output_name,
                    "output_path": str(output_path),
                    "rows": int(len(labeled)),
                }
            )
    manifest = {
        "generated_at": generated_at,
        "source_zip": str(zip_path),
        "purpose": "first A-grade independent validation set",
        "selection_rule": "cell_02 and cell_03 held out; Q_BOL from RPT0 best CC DChg; validation trace from latest complete CC DChg RPT",
        "results": results,
    }
    manifest_path = OUTPUT_DIR / "uconn_isu_ilcc_first_a_validation_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    print(json.dumps(build_validation_set(), ensure_ascii=False, indent=2))
