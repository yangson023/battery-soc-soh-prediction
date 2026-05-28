from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import app
from tools.development_log import append_suggestion


FORMAL_DIR = app.ROOT_DIR / "formal_evaluation"
FIGURE_DIR = FORMAL_DIR / "figures"
RECORD_DIR = FORMAL_DIR / "records"
VALIDATION_FILES = [
    app.ROOT_DIR / "reference_labels" / "validation_uconn_isu_ilcc_cell_02_rpt034_A_reference.csv",
    app.ROOT_DIR / "reference_labels" / "validation_uconn_isu_ilcc_cell_03_rpt037_A_reference.csv",
]
TRAIN_FILES = [app.PAIR_DATA_FILES[0]]


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        Path("C:/Windows/Fonts/msyhbd.ttc" if bold else "C:/Windows/Fonts/msyh.ttc"),
        Path("C:/Windows/Fonts/simhei.ttf"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return ImageFont.truetype(str(candidate), size=size)
    return ImageFont.load_default()


def _metric_value(metrics: dict[str, Any], target: str, metric: str) -> float | None:
    value = (metrics.get(target) or {}).get(metric)
    return float(value) if value is not None else None


def _score(metrics: dict[str, Any]) -> float:
    values = [
        value
        for value in (
            _metric_value(metrics, "soc", "rmse"),
            _metric_value(metrics, "soh", "rmse"),
        )
        if value is not None
    ]
    return float(np.mean(values)) if values else float("inf")


def _format(value: float | None, digits: int = 3) -> str:
    return "--" if value is None else f"{value:.{digits}f}"


def evaluate_saved_champion(validation_files: list[Path]) -> dict[str, Any]:
    metadata_path = app.MODEL_DIR / "champion_metadata.json"
    weights_path = app.MODEL_DIR / "champion_lstm_transformer.npz"
    if not metadata_path.exists() or not weights_path.exists():
        raise ValueError("尚未找到已保存冠军模型，请先完成冠军模型训练。")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    records = app.load_records([str(path) for path in validation_files])
    x, y_true, names = app.make_windows(records)
    with np.load(weights_path) as bundle:
        lstm_model = app.NumpyLSTMRegressor(
            input_dim=len(app.FEATURES),
            hidden_dim=int(bundle["lstm_Wy"].shape[0]),
            output_dim=int(bundle["lstm_Wy"].shape[1]),
        )
        lstm_model.W = bundle["lstm_W"]
        lstm_model.b = bundle["lstm_b"]
        lstm_model.Wy = bundle["lstm_Wy"]
        lstm_model.by = bundle["lstm_by"]
        transformer_model = app.NumpyTransformerRegressor(
            input_dim=len(app.FEATURES),
            model_dim=int(bundle["transformer_W_in"].shape[1]),
            heads=int(bundle["transformer_Wq"].shape[0]),
            output_dim=int(bundle["transformer_head_coef"].shape[1]),
        )
        transformer_model.W_in = bundle["transformer_W_in"]
        transformer_model.b_in = bundle["transformer_b_in"]
        transformer_model.Wq = bundle["transformer_Wq"]
        transformer_model.Wk = bundle["transformer_Wk"]
        transformer_model.Wv = bundle["transformer_Wv"]
        transformer_model.Wo = bundle["transformer_Wo"]
        transformer_model.Wff1 = bundle["transformer_Wff1"]
        transformer_model.bff1 = bundle["transformer_bff1"]
        transformer_model.Wff2 = bundle["transformer_Wff2"]
        transformer_model.bff2 = bundle["transformer_bff2"]
        transformer_model.head_coef = bundle["transformer_head_coef"]
        scaler = {"mean": bundle["scaler_mean"].tolist(), "std": bundle["scaler_std"].tolist()}
        calibration = {
            "soc": {"a": float(bundle["soc_cal"][0]), "b": float(bundle["soc_cal"][1])},
            "soh": {"a": float(bundle["soh_cal"][0]), "b": float(bundle["soh_cal"][1])},
        }
    x_std = app.transform_with_scaler(x, scaler)
    model_info = metadata["model_info"]
    raw = (
        lstm_model.predict(x_std) * float(model_info["lstm_weight"])
        + transformer_model.predict(x_std) * float(model_info["transformer_weight"])
    )
    pred = app.calibrated_windows(raw, calibration["soc"], calibration["soh"])
    metrics = app.calculate_validation_metrics(records, names, y_true, pred)
    return {
        "model": "Saved Champion Ensemble",
        "metrics": metrics,
        "score": _score(metrics),
        "validation_windows": int(len(names)),
        "training_sources": metadata.get("training_sources", []),
        "validation_sources": [path.name for path in validation_files],
        "saved_at": metadata.get("saved_at"),
    }


def evaluate_retrained_baselines(validation_files: list[Path]) -> list[dict[str, Any]]:
    result = app.run_partitioned_pipeline(
        TRAIN_FILES,
        [str(path) for path in validation_files],
        [],
        include_proxy_soc=False,
        save_processed=False,
    )
    baselines = []
    for item in result["baseline_comparison"]:
        if item["model"] in {"LSTM", "Transformer"}:
            baselines.append(
                {
                    "model": f"Retrained {item['model']}",
                    "metrics": item["metrics"],
                    "score": float(item["score"]),
                    "validation_windows": int(result["validation_samples"]),
                    "training_sources": [Path(path).name for path in TRAIN_FILES],
                    "validation_sources": [path.name for path in validation_files],
                }
            )
    return baselines


def _metrics_chart(results: list[dict[str, Any]], target: Path) -> None:
    image = Image.new("RGB", (1700, 980), "#F7FBFA")
    draw = ImageDraw.Draw(image)
    navy, teal, gold, muted, grid = "#183B4B", "#138A77", "#D7A234", "#526A70", "#D6E3E1"
    draw.rectangle((0, 0, 1700, 118), fill=navy)
    draw.text((70, 34), "A 级独立验证集正式精度评估", font=_font(36, True), fill="white")
    draw.text((72, 135), "UConn-ISU-ILCC cell_02 / cell_03，验证集未参与训练；RMSE 越低越好", font=_font(21), fill=muted)
    values = [
        value
        for result in results
        for value in (_metric_value(result["metrics"], "soc", "rmse"), _metric_value(result["metrics"], "soh", "rmse"))
        if value is not None
    ]
    ceiling = max(values + [1.0]) * 1.18
    x0, y0, x1, y1 = 155, 275, 1550, 725
    for index in range(6):
        y = y1 - int((y1 - y0) * index / 5)
        draw.line((x0, y, x1, y), fill=grid, width=2)
        draw.text((78, y - 13), f"{ceiling * index / 5:.1f}", font=_font(17), fill=muted)
    group_w = (x1 - x0) / max(1, len(results))
    colors = [teal, gold]
    labels = ["SOC RMSE", "SOH RMSE"]
    for group, result in enumerate(results):
        gx = x0 + int(group_w * group + group_w * 0.18)
        for index, target_name in enumerate(("soc", "soh")):
            value = _metric_value(result["metrics"], target_name, "rmse")
            if value is None:
                continue
            bh = int(float(value) / ceiling * (y1 - y0))
            bx = gx + index * 82
            draw.rounded_rectangle((bx, y1 - bh, bx + 58, y1), 8, fill=colors[index])
            draw.text((bx - 5, y1 - bh - 34), f"{value:.2f}%", font=_font(18, True), fill=navy)
        draw.text((gx - 25, y1 + 22), result["model"], font=_font(18, True), fill=navy)
        draw.text((gx - 25, y1 + 55), f"综合 RMSE {_format(result['score'])}", font=_font(17), fill=muted)
    draw.rounded_rectangle((155, 825, 1550, 910), 12, fill="#E9F5F2")
    draw.text((185, 852), "结论提示：当前模型训练源仍主要为代理标签数据，正式 A 级验证揭示了跨数据集迁移差距；下一轮应使用 A 级标签参与校准或迁移学习。", font=_font(20, True), fill=navy)
    for idx, (label, color) in enumerate(zip(labels, colors)):
        draw.rectangle((1200 + idx * 170, 148, 1228 + idx * 170, 176), fill=color)
        draw.text((1238 + idx * 170, 146), label, font=_font(17), fill=muted)
    image.save(target)


def write_markdown(event: dict[str, Any], target: Path) -> None:
    lines = [
        "# A 级独立验证正式评估日志",
        "",
        f"## {event['event_id']} {event['title']}",
        "",
        f"- 时间：{event['timestamp']}",
        f"- 验证集：{', '.join(event['validation_sources'])}",
        f"- 说明：{event['interpretation']}",
        "",
        "| 模型 | SOC MAE | SOC RMSE | SOC R2 | SOH MAE | SOH RMSE | SOH R2 | 综合 RMSE |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for result in event["results"]:
        m = result["metrics"]
        lines.append(
            "| "
            + " | ".join(
                [
                    result["model"],
                    f"{_format(_metric_value(m, 'soc', 'mae'))}%",
                    f"{_format(_metric_value(m, 'soc', 'rmse'))}%",
                    _format(_metric_value(m, "soc", "r2")),
                    f"{_format(_metric_value(m, 'soh', 'mae'))}%",
                    f"{_format(_metric_value(m, 'soh', 'rmse'))}%",
                    _format(_metric_value(m, "soh", "r2")),
                    _format(result["score"]),
                ]
            )
            + " |"
        )
    lines.extend(["", "## 下一步建议", ""])
    for item in event["next_steps"]:
        lines.append(f"- {item}")
    target.write_text("\n".join(lines), encoding="utf-8")


def run_formal_evaluation() -> dict[str, Any]:
    for directory in (FORMAL_DIR, FIGURE_DIR, RECORD_DIR):
        directory.mkdir(parents=True, exist_ok=True)
    history_path = FORMAL_DIR / "formal_evaluation_history.json"
    history = json.loads(history_path.read_text(encoding="utf-8")) if history_path.exists() else []
    timestamp = datetime.now().isoformat(timespec="seconds")
    event_id = f"FEV-{timestamp[:10].replace('-', '')}-{len(history) + 1:03d}"
    validation_files = [path for path in VALIDATION_FILES if path.exists()]
    if len(validation_files) != len(VALIDATION_FILES):
        missing = [str(path) for path in VALIDATION_FILES if not path.exists()]
        raise FileNotFoundError("缺少 A 级验证文件：" + ", ".join(missing))
    results = [evaluate_saved_champion(validation_files)] + evaluate_retrained_baselines(validation_files)
    results = sorted(results, key=lambda item: item["score"])
    event = {
        "event_id": event_id,
        "timestamp": timestamp,
        "title": "UConn-ISU-ILCC 首批 A 级独立验证正式评估",
        "type": "formal_a_grade_validation",
        "validation_sources": [path.name for path in validation_files],
        "training_sources": [Path(path).name for path in TRAIN_FILES],
        "results": results,
        "champion": min(results, key=lambda item: item["score"])["model"],
        "interpretation": "本次验证集含逐点 SOC 与循环 SOH 真值，属于可报告的正式独立验证；训练源仍主要来自代理标签，结果用于暴露当前模型跨数据集迁移差距。",
        "next_steps": [
            "P0：用 A 级验证集进行校准/迁移学习，降低 SOC 跨域误差。",
            "P1：追加 cell_04 至 cell_08，验证不同循环工况下指标是否稳定。",
            "P1：增加 SOC 分段误差与 SOH 健康阶段误差，定位 LFP 平台区间误差来源。",
        ],
    }
    figure_path = FIGURE_DIR / f"{event_id}_formal_metrics.png"
    _metrics_chart(results, figure_path)
    event["figures"] = [str(figure_path)]
    record_path = RECORD_DIR / f"{event_id}.json"
    record_path.write_text(json.dumps(event, ensure_ascii=False, indent=2), encoding="utf-8")
    history.append(event)
    history_path.write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
    markdown_path = FORMAL_DIR / "FORMAL_EVALUATION_LOG.md"
    write_markdown(event, markdown_path)
    append_suggestion(
        app.ROOT_DIR,
        {
            "created_at": timestamp,
            "category": "模型实验",
            "priority": "P0",
            "status": "已完成",
            "text": f"完成首批 A 级独立验证正式评估：最佳模型为 {event['champion']}，结果已归档为 {event_id}。",
            "source": "正式评估自动记录",
            "dedupe_key": event_id,
        },
    )
    return {
        "event_id": event_id,
        "record_path": str(record_path),
        "markdown_path": str(markdown_path),
        "figures": event["figures"],
        "results": results,
    }


if __name__ == "__main__":
    print(json.dumps(run_formal_evaluation(), ensure_ascii=False, indent=2))
