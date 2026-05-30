from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np

import app
from tools.development_log import append_suggestion
from tools.second_life_transfer_calibration import _load_champion


SOURCE_METADATA = app.MODEL_DIR / "champion_lstm_transformer_transfer_secondlife_metadata.json"
MODEL_PATH = app.MODEL_DIR / "champion_lstm_transformer_transfer_secondlife_soh_only.npz"
METADATA_PATH = app.MODEL_DIR / "champion_lstm_transformer_transfer_secondlife_soh_only_metadata.json"


def build_soh_only_candidate() -> dict[str, object]:
    if not SOURCE_METADATA.exists():
        raise FileNotFoundError("Missing transfer candidate metadata. Run second_life_transfer_calibration first.")
    timestamp = datetime.now().isoformat(timespec="seconds")
    source = json.loads(SOURCE_METADATA.read_text(encoding="utf-8"))
    transfer = {
        "soc": {"a": 1.0, "b": 0.0},
        "soh": source["transfer_layer"]["soh"],
    }
    model = _load_champion()
    src = model["bundle"]
    np.savez_compressed(
        MODEL_PATH,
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
        soc_cal=src["soc_cal"],
        soh_cal=src["soh_cal"],
        transfer_soc=np.asarray([transfer["soc"]["a"], transfer["soc"]["b"]], dtype=float),
        transfer_soh=np.asarray([transfer["soh"]["a"], transfer["soh"]["b"]], dtype=float),
    )
    metadata = {
        "saved_at": timestamp,
        "model_name": "Champion ensemble with Second-Life SOH-only transfer calibration",
        "base_model": str(model["weights_path"]),
        "source_candidate": str(SOURCE_METADATA),
        "candidate_model": str(MODEL_PATH),
        "transfer_layer": transfer,
        "reason": "Segmented review found SOC degradation in the 20-40% plateau band; keep old SOC output and retain SOH transfer gain.",
        "promotion_status": "pending_segmented_review",
    }
    METADATA_PATH.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    append_suggestion(
        app.ROOT_DIR,
        {
            "created_at": timestamp,
            "category": "模型实验",
            "priority": "P0",
            "status": "已完成",
            "text": "基于分段误差审核生成 SOH-only 迁移候选：保留 SOH 校准收益，SOC 输出退回旧冠军以避免平台区退化。",
            "source": "分段审核后自动修正",
            "dedupe_key": "soh-only-transfer-candidate-built",
        },
    )
    return {
        "candidate_model": str(MODEL_PATH),
        "candidate_metadata": str(METADATA_PATH),
        "transfer_layer": transfer,
    }


if __name__ == "__main__":
    print(json.dumps(build_soh_only_candidate(), ensure_ascii=False, indent=2))
