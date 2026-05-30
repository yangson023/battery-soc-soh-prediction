from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np

import app
from tools.development_log import append_suggestion


CANDIDATE_MODEL = app.MODEL_DIR / "champion_lstm_transformer_transfer_secondlife_soh_only.npz"
CANDIDATE_METADATA = app.MODEL_DIR / "champion_lstm_transformer_transfer_secondlife_soh_only_metadata.json"
SEGMENT_RECORD = app.ROOT_DIR / "transfer_calibration" / "segmented_analysis" / "records" / "SEG-20260529-002.json"
CHAMPION_MODEL = app.MODEL_DIR / "champion_lstm_transformer.npz"
CHAMPION_METADATA = app.MODEL_DIR / "champion_metadata.json"
ARCHIVE_DIR = app.MODEL_DIR / "archive"


def _compose_calibration(base_cal: np.ndarray, transfer: np.ndarray) -> np.ndarray:
    transfer_a = float(transfer[0])
    transfer_b_pct = float(transfer[1]) * 100.0
    return np.asarray([transfer_a * float(base_cal[0]), transfer_a * float(base_cal[1]) + transfer_b_pct], dtype=float)


def promote() -> dict[str, object]:
    if not CANDIDATE_MODEL.exists() or not CANDIDATE_METADATA.exists():
        raise FileNotFoundError("SOH-only transfer candidate is missing.")
    if not SEGMENT_RECORD.exists():
        raise FileNotFoundError("Segmented review record is missing.")
    timestamp = datetime.now().isoformat(timespec="seconds")
    stamp = timestamp[:19].replace("-", "").replace(":", "").replace("T", "_")
    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    backup_model = ARCHIVE_DIR / f"champion_lstm_transformer_before_soh_only_{stamp}.npz"
    backup_metadata = ARCHIVE_DIR / f"champion_metadata_before_soh_only_{stamp}.json"
    if CHAMPION_MODEL.exists():
        shutil.copy2(CHAMPION_MODEL, backup_model)
    if CHAMPION_METADATA.exists():
        shutil.copy2(CHAMPION_METADATA, backup_metadata)
    candidate_metadata = json.loads(CANDIDATE_METADATA.read_text(encoding="utf-8"))
    segment_record = json.loads(SEGMENT_RECORD.read_text(encoding="utf-8"))
    with np.load(CANDIDATE_MODEL) as src:
        soc_cal = _compose_calibration(src["soc_cal"], src["transfer_soc"])
        soh_cal = _compose_calibration(src["soh_cal"], src["transfer_soh"])
        np.savez_compressed(
            CHAMPION_MODEL,
            lstm_W=src["lstm_W"],
            lstm_b=src["lstm_b"],
            lstm_Wy=src["lstm_Wy"],
            lstm_by=src["lstm_by"],
            transformer_W_in=src["transformer_W_in"],
            transformer_b_in=src["transformer_b_in"],
            transformer_Wq=src["transformer_Wq"],
            transformer_Wk=src["transformer_Wk"],
            transformer_Wv=src["transformer_Wv"],
            transformer_Wo=src["transformer_Wo"],
            transformer_Wff1=src["transformer_Wff1"],
            transformer_bff1=src["transformer_bff1"],
            transformer_Wff2=src["transformer_Wff2"],
            transformer_bff2=src["transformer_bff2"],
            transformer_head_coef=src["transformer_head_coef"],
            scaler_mean=src["scaler_mean"],
            scaler_std=src["scaler_std"],
            soc_cal=soc_cal,
            soh_cal=soh_cal,
        )
    metadata = json.loads(CHAMPION_METADATA.read_text(encoding="utf-8")) if backup_metadata.exists() else {}
    model_info = dict(metadata.get("model_info") or {})
    model_info["name"] = "LSTM + Transformer Encoder ensemble + SOH-only Second-Life transfer calibration"
    model_info["transfer_strategy"] = "SOH-only calibration; SOC remains unchanged to protect LFP plateau bands."
    metadata.update(
        {
            "saved_at": timestamp,
            "model_name": "LSTM + Transformer Encoder ensemble + SOH-only Second-Life transfer calibration",
            "model_info": model_info,
            "weights_path": str(CHAMPION_MODEL),
            "promoted_from": str(CANDIDATE_MODEL),
            "promotion_record": str(SEGMENT_RECORD),
            "promotion_status": "promoted_after_segmented_review",
            "previous_champion_backup": {
                "weights_path": str(backup_model),
                "metadata_path": str(backup_metadata),
            },
            "transfer_layer": candidate_metadata["transfer_layer"],
            "validation_evidence": {
                "overall": segment_record["overall"],
                "criteria": segment_record["criteria"],
                "figures": segment_record.get("figures", []),
            },
            "label_warning": "Current champion was promoted after A-grade segmented review. MathWorks SOH remains relative to second-life starting capacity.",
        }
    )
    CHAMPION_METADATA.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    append_suggestion(
        app.ROOT_DIR,
        {
            "created_at": timestamp,
            "category": "模型实验",
            "priority": "P0",
            "status": "已完成",
            "text": "SOH-only Second-Life 迁移候选已通过分段审核并晋级为当前冠军模型，旧冠军已归档备份。",
            "source": "冠军晋级自动记录",
            "dedupe_key": "soh-only-transfer-promoted",
        },
    )
    return {
        "champion_model": str(CHAMPION_MODEL),
        "champion_metadata": str(CHAMPION_METADATA),
        "backup_model": str(backup_model),
        "backup_metadata": str(backup_metadata),
        "soc_cal": soc_cal.tolist(),
        "soh_cal": soh_cal.tolist(),
        "promotion_record": str(SEGMENT_RECORD),
    }


if __name__ == "__main__":
    print(json.dumps(promote(), ensure_ascii=False, indent=2))
