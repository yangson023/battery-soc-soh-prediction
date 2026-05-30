from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import app
from tools.development_log import append_suggestion


OUTPUT_DIR = app.ROOT_DIR / "transfer_calibration"
FIGURE_DIR = OUTPUT_DIR / "figures"
RECORD_DIR = OUTPUT_DIR / "records"
MODEL_PATH = app.MODEL_DIR / "champion_lstm_transformer_transfer_secondlife.npz"
METADATA_PATH = app.MODEL_DIR / "champion_lstm_transformer_transfer_secondlife_metadata.json"

TRAIN_GLOB = "second_life_split/train/train_mathworks_secondlife_*_A_reference.csv"
UCONN_VALIDATION = [
    app.REFERENCE_LABEL_DIR / "validation_uconn_isu_ilcc_cell_02_rpt034_A_reference.csv",
    app.REFERENCE_LABEL_DIR / "validation_uconn_isu_ilcc_cell_03_rpt037_A_reference.csv",
]
MATHWORKS_VALIDATION_GLOB = "reference_labels/validation_mathworks_secondlife_*_A_reference.csv"


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        Path("C:/Windows/Fonts/msyhbd.ttc" if bold else "C:/Windows/Fonts/msyh.ttc"),
        Path("C:/Windows/Fonts/simhei.ttf"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return ImageFont.truetype(str(candidate), size=size)
    return ImageFont.load_default()


def _metric(metrics: dict[str, Any], target: str, name: str) -> float | None:
    value = (metrics.get(target) or {}).get(name)
    return float(value) if value is not None else None


def _score(metrics: dict[str, Any]) -> float:
    values = [_metric(metrics, "soc", "rmse"), _metric(metrics, "soh", "rmse")]
    finite = [value for value in values if value is not None and np.isfinite(value)]
    return float(np.mean(finite)) if finite else float("inf")


def _format(value: float | None, digits: int = 3) -> str:
    return "--" if value is None else f"{value:.{digits}f}"


def _load_champion() -> dict[str, Any]:
    weights_path = app.MODEL_DIR / "champion_lstm_transformer.npz"
    metadata_path = app.MODEL_DIR / "champion_metadata.json"
    if not weights_path.exists() or not metadata_path.exists():
        raise FileNotFoundError("Missing saved champion model. Run champion training before transfer calibration.")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    bundle = np.load(weights_path)
    lstm = app.NumpyLSTMRegressor(
        input_dim=len(app.FEATURES),
        hidden_dim=int(bundle["lstm_Wy"].shape[0]),
        output_dim=int(bundle["lstm_Wy"].shape[1]),
    )
    lstm.W = bundle["lstm_W"]
    lstm.b = bundle["lstm_b"]
    lstm.Wy = bundle["lstm_Wy"]
    lstm.by = bundle["lstm_by"]
    transformer = app.NumpyTransformerRegressor(
        input_dim=len(app.FEATURES),
        model_dim=int(bundle["transformer_W_in"].shape[1]),
        heads=int(bundle["transformer_Wq"].shape[0]),
        output_dim=int(bundle["transformer_head_coef"].shape[1]),
    )
    transformer.W_in = bundle["transformer_W_in"]
    transformer.b_in = bundle["transformer_b_in"]
    transformer.Wq = bundle["transformer_Wq"]
    transformer.Wk = bundle["transformer_Wk"]
    transformer.Wv = bundle["transformer_Wv"]
    transformer.Wo = bundle["transformer_Wo"]
    transformer.Wff1 = bundle["transformer_Wff1"]
    transformer.bff1 = bundle["transformer_bff1"]
    transformer.Wff2 = bundle["transformer_Wff2"]
    transformer.bff2 = bundle["transformer_bff2"]
    transformer.head_coef = bundle["transformer_head_coef"]
    return {
        "bundle": bundle,
        "metadata": metadata,
        "lstm": lstm,
        "transformer": transformer,
        "scaler": {"mean": bundle["scaler_mean"].tolist(), "std": bundle["scaler_std"].tolist()},
        "calibration": {
            "soc": {"a": float(bundle["soc_cal"][0]), "b": float(bundle["soc_cal"][1])},
            "soh": {"a": float(bundle["soh_cal"][0]), "b": float(bundle["soh_cal"][1])},
        },
        "weights_path": weights_path,
    }


def _raw_predictions(model: dict[str, Any], x: np.ndarray) -> np.ndarray:
    x_std = app.transform_with_scaler(x, model["scaler"])
    info = model["metadata"]["model_info"]
    return (
        model["lstm"].predict(x_std) * float(info["lstm_weight"])
        + model["transformer"].predict(x_std) * float(info["transformer_weight"])
    )


def _old_adjusted_predictions(model: dict[str, Any], x: np.ndarray) -> np.ndarray:
    raw = _raw_predictions(model, x)
    return app.calibrated_windows(raw, model["calibration"]["soc"], model["calibration"]["soh"])


def _fit_transfer_layer(
    old_pred: np.ndarray,
    y_true: np.ndarray,
    names: list[str],
    *,
    lr: float = 0.002,
    epochs: int = 900,
    distill_strength: float = 0.35,
    ridge_strength: float = 0.03,
) -> tuple[dict[str, dict[str, float]], list[dict[str, float]]]:
    counts: dict[str, int] = {}
    for name in names:
        counts[name] = counts.get(name, 0) + 1
    weights = np.asarray([1.0 / counts[name] for name in names], dtype=float)
    weights = weights / np.sum(weights)
    params = {"soc": {"a": 1.0, "b": 0.0}, "soh": {"a": 1.0, "b": 0.0}}
    history: list[dict[str, float]] = []
    for epoch in range(epochs):
        total_loss = 0.0
        for index, target in enumerate(("soc", "soh")):
            a = params[target]["a"]
            b = params[target]["b"]
            old = old_pred[:, index]
            truth = y_true[:, index]
            new = a * old + b
            supervised = new - truth
            distill = new - old
            loss = float(
                np.sum(weights * supervised**2)
                + distill_strength * np.sum(weights * distill**2)
                + ridge_strength * ((a - 1.0) ** 2 + b**2)
            )
            total_loss += loss
            grad_a = float(
                2.0 * np.sum(weights * supervised * old)
                + 2.0 * distill_strength * np.sum(weights * distill * old)
                + 2.0 * ridge_strength * (a - 1.0)
            )
            grad_b = float(
                2.0 * np.sum(weights * supervised)
                + 2.0 * distill_strength * np.sum(weights * distill)
                + 2.0 * ridge_strength * b
            )
            params[target]["a"] = float(np.clip(a - lr * grad_a, 0.45, 1.55))
            params[target]["b"] = float(np.clip(b - lr * grad_b, -0.45, 0.45))
        if epoch % 25 == 0 or epoch == epochs - 1:
            history.append({"epoch": epoch + 1, "loss": total_loss})
    return params, history


def _apply_transfer(old_adjusted: np.ndarray, transfer: dict[str, dict[str, float]]) -> np.ndarray:
    pred = old_adjusted.copy()
    pred[:, 0] = np.clip(transfer["soc"]["a"] * old_adjusted[:, 0] + transfer["soc"]["b"], 0.0, 1.0)
    pred[:, 1] = np.clip(transfer["soh"]["a"] * old_adjusted[:, 1] + transfer["soh"]["b"], 0.0, 1.2)
    return pred


def _evaluate(
    label: str,
    files: list[Path],
    model: dict[str, Any],
    transfer: dict[str, dict[str, float]] | None,
) -> dict[str, Any]:
    records = app.load_records([str(path) for path in files])
    x, y, names = app.make_windows(records)
    old_adjusted = _old_adjusted_predictions(model, x)
    pred = _apply_transfer(old_adjusted, transfer) if transfer else old_adjusted
    metrics = app.calculate_validation_metrics(records, names, y, pred)
    return {
        "dataset": label,
        "files": [path.name for path in files],
        "windows": int(len(names)),
        "metrics": metrics,
        "score": _score(metrics),
    }


def _save_candidate_model(model: dict[str, Any], transfer: dict[str, dict[str, float]], event: dict[str, Any]) -> None:
    src = model["bundle"]
    app.MODEL_DIR.mkdir(parents=True, exist_ok=True)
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
        "saved_at": event["timestamp"],
        "model_name": "Champion ensemble with Second-Life low-rate transfer calibration",
        "base_model": str(model["weights_path"]),
        "candidate_model": str(MODEL_PATH),
        "transfer_layer": transfer,
        "event_id": event["event_id"],
        "promotion_status": event["promotion_status"],
        "training_sources": event["training_sources"],
        "validation_summary": event["validation_summary"],
        "note": "Candidate only; it does not replace champion_lstm_transformer.npz unless promotion criteria are met.",
    }
    METADATA_PATH.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")


def _chart(event: dict[str, Any], target: Path) -> None:
    image = Image.new("RGB", (1800, 1080), "#F6FBFA")
    draw = ImageDraw.Draw(image)
    navy, teal, gold, coral, grid, muted = "#132E3A", "#109179", "#E5B847", "#EF6C57", "#D8E7E3", "#5D7176"
    draw.rectangle((0, 0, 1800, 124), fill=navy)
    draw.text((68, 34), "Second-Life 低学习率迁移校准效果", font=_font(38, True), fill="white")
    draw.text((70, 142), "旧冠军 vs 迁移候选；综合 RMSE 越低越好，验证集未参与训练", font=_font(23), fill=muted)
    datasets = ["UConn-ISU-ILCC", "MathWorks Second-Life", "Combined A-grade"]
    max_value = 1.0
    bars: list[tuple[str, str, float]] = []
    for dataset in datasets:
        for model_name in ("old_champion", "transfer_candidate"):
            value = event["results"][model_name][dataset]["score"]
            if np.isfinite(value):
                max_value = max(max_value, float(value))
            bars.append((dataset, model_name, float(value)))
    max_value *= 1.2
    x0, y0, x1, y1 = 145, 278, 1640, 760
    for index in range(6):
        y = y1 - int((y1 - y0) * index / 5)
        draw.line((x0, y, x1, y), fill=grid, width=2)
        draw.text((70, y - 13), f"{max_value * index / 5:.1f}", font=_font(18), fill=muted)
    group_w = (x1 - x0) / len(datasets)
    for group, dataset in enumerate(datasets):
        gx = x0 + int(group_w * group + group_w * 0.22)
        old_value = event["results"]["old_champion"][dataset]["score"]
        new_value = event["results"]["transfer_candidate"][dataset]["score"]
        for offset, (value, color, label) in enumerate(((old_value, coral, "旧冠军"), (new_value, teal, "迁移候选"))):
            height = int(float(value) / max_value * (y1 - y0))
            bx = gx + offset * 92
            draw.rounded_rectangle((bx, y1 - height, bx + 66, y1), 8, fill=color)
            draw.text((bx - 6, y1 - height - 34), f"{value:.2f}", font=_font(18, True), fill=navy)
            draw.text((bx - 2, y1 + 18), label, font=_font(16), fill=muted)
        draw.text((gx - 42, y1 + 58), dataset, font=_font(18, True), fill=navy)
        delta = old_value - new_value
        delta_text = f"改善 {delta:.2f}" if delta >= 0 else f"退化 {abs(delta):.2f}"
        draw.text((gx - 12, y1 + 92), delta_text, font=_font(17, True), fill=teal if delta >= 0 else coral)
    box_y = 880
    draw.rounded_rectangle((85, box_y, 1715, 1008), 14, fill="#EAF6F2")
    summary = event["summary"]
    draw.text((120, box_y + 24), f"晋级状态：{event['promotion_status']}", font=_font(24, True), fill=navy)
    draw.text(
        (120, box_y + 65),
        f"综合 A 级 RMSE：旧冠军 {summary['old_combined_score']:.3f}，候选 {summary['candidate_combined_score']:.3f}，变化 {summary['combined_improvement_pct']:.1f}%。",
        font=_font(21),
        fill=muted,
    )
    draw.text(
        (120, box_y + 96),
        "说明：候选只更新输出校准层，并加入旧模型保持项；验证集始终隔离，因此可用于判断是否晋级。",
        font=_font(20),
        fill=muted,
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    image.save(target)


def _markdown(event: dict[str, Any], target: Path) -> None:
    lines = [
        "# Second-Life 低学习率迁移校准记录",
        "",
        f"- 事件编号：{event['event_id']}",
        f"- 时间：{event['timestamp']}",
        f"- 训练补充文件：{len(event['training_sources'])} 个",
        f"- 候选模型：`{event['candidate_model']}`",
        f"- 晋级状态：{event['promotion_status']}",
        "",
        "## 迁移校准参数",
        "",
        "| 目标 | a | b |",
        "| --- | ---: | ---: |",
        f"| SOC | {event['transfer_layer']['soc']['a']:.6f} | {event['transfer_layer']['soc']['b']:.6f} |",
        f"| SOH | {event['transfer_layer']['soh']['a']:.6f} | {event['transfer_layer']['soh']['b']:.6f} |",
        "",
        "## 实际验证结果",
        "",
        "| 验证集 | 模型 | SOC MAE | SOC RMSE | SOH MAE | SOH RMSE | 综合 RMSE |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for dataset in event["datasets"]:
        for key, label in (("old_champion", "旧冠军"), ("transfer_candidate", "迁移候选")):
            item = event["results"][key][dataset]
            m = item["metrics"]
            lines.append(
                f"| {dataset} | {label} | "
                f"{_format(_metric(m, 'soc', 'mae'))}% | {_format(_metric(m, 'soc', 'rmse'))}% | "
                f"{_format(_metric(m, 'soh', 'mae'))}% | {_format(_metric(m, 'soh', 'rmse'))}% | "
                f"{_format(item['score'])} |"
            )
    lines.extend(
        [
            "",
            "## 结论",
            "",
            event["interpretation"],
            "",
            "## 下一步",
            "",
        ]
    )
    for step in event["next_steps"]:
        lines.append(f"- {step}")
    target.write_text("\n".join(lines), encoding="utf-8")


def run_transfer_calibration() -> dict[str, Any]:
    for directory in (OUTPUT_DIR, FIGURE_DIR, RECORD_DIR):
        directory.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().isoformat(timespec="seconds")
    history_path = OUTPUT_DIR / "transfer_calibration_history.json"
    history = json.loads(history_path.read_text(encoding="utf-8")) if history_path.exists() else []
    event_id = f"TRF-{timestamp[:10].replace('-', '')}-{len(history) + 1:03d}"
    train_files = sorted(app.ROOT_DIR.glob(TRAIN_GLOB))
    mathworks_validation = sorted(app.ROOT_DIR.glob(MATHWORKS_VALIDATION_GLOB))
    uconn_validation = [path for path in UCONN_VALIDATION if path.exists()]
    if not train_files:
        raise FileNotFoundError("No Second-Life transfer training files found.")
    if len(uconn_validation) != len(UCONN_VALIDATION) or not mathworks_validation:
        raise FileNotFoundError("A-grade validation files are incomplete.")
    model = _load_champion()
    train_records = app.load_records([str(path) for path in train_files])
    train_x, train_y, train_names = app.make_windows(train_records)
    old_train = _old_adjusted_predictions(model, train_x)
    transfer, history_points = _fit_transfer_layer(old_train, train_y, train_names)
    datasets = {
        "UConn-ISU-ILCC": uconn_validation,
        "MathWorks Second-Life": mathworks_validation,
        "Combined A-grade": uconn_validation + mathworks_validation,
    }
    results = {"old_champion": {}, "transfer_candidate": {}}
    for dataset, files in datasets.items():
        results["old_champion"][dataset] = _evaluate(dataset, files, model, None)
        results["transfer_candidate"][dataset] = _evaluate(dataset, files, model, transfer)
    old_score = results["old_champion"]["Combined A-grade"]["score"]
    new_score = results["transfer_candidate"]["Combined A-grade"]["score"]
    improvement = (old_score - new_score) / old_score * 100.0 if old_score > 0 else 0.0
    old_combined = results["old_champion"]["Combined A-grade"]["metrics"]
    new_combined = results["transfer_candidate"]["Combined A-grade"]["metrics"]
    soc_mae_delta = (_metric(new_combined, "soc", "mae") or 0.0) - (_metric(old_combined, "soc", "mae") or 0.0)
    soh_mae_delta = (_metric(new_combined, "soh", "mae") or 0.0) - (_metric(old_combined, "soh", "mae") or 0.0)
    promoted = improvement >= 10.0 and soc_mae_delta <= 2.0 and soh_mae_delta <= 2.0
    promotion_status = "可晋级为新冠军" if promoted else "保留为候选模型，暂不覆盖冠军"
    interpretation = (
        "迁移候选在综合 A 级验证集上达到晋级阈值，可进入冠军替换审核。"
        if promoted
        else "迁移候选提供了实际校准依据，但尚未同时满足综合 RMSE 明显下降和 SOC/SOH 不恶化的晋级条件，因此应先作为候选保留。"
    )
    event = {
        "event_id": event_id,
        "timestamp": timestamp,
        "type": "second_life_low_rate_transfer_calibration",
        "training_sources": [path.name for path in train_files],
        "datasets": list(datasets.keys()),
        "transfer_layer": transfer,
        "loss_history": history_points,
        "results": results,
        "summary": {
            "old_combined_score": old_score,
            "candidate_combined_score": new_score,
            "combined_improvement_pct": improvement,
            "soc_mae_delta": soc_mae_delta,
            "soh_mae_delta": soh_mae_delta,
        },
        "promotion_status": promotion_status,
        "interpretation": interpretation,
        "candidate_model": str(MODEL_PATH),
        "candidate_metadata": str(METADATA_PATH),
        "next_steps": [
            "若候选未晋级，继续尝试更小 distillation_strength 网格或按数据源分组校准，而不是直接全量重训。",
            "下一轮正式训练应输出分 SOC 区间与分 SOH 区间误差，定位 LFP 平台区和重度衰减段的主要误差。",
            "若综合 A 级指标稳定改善，再考虑开放 LSTM 输出层或 Transformer head 做低学习率微调。",
        ],
    }
    event["validation_summary"] = {
        dataset: {
            "files": len(files),
            "windows": results["transfer_candidate"][dataset]["windows"],
        }
        for dataset, files in datasets.items()
    }
    _save_candidate_model(model, transfer, event)
    figure_path = FIGURE_DIR / f"{event_id}_transfer_calibration_metrics.png"
    _chart(event, figure_path)
    markdown_path = OUTPUT_DIR / "TRANSFER_CALIBRATION_LOG.md"
    _markdown(event, markdown_path)
    record_path = RECORD_DIR / f"{event_id}.json"
    event["figures"] = [str(figure_path)]
    event["record_path"] = str(record_path)
    event["markdown_path"] = str(markdown_path)
    record_path.write_text(json.dumps(event, ensure_ascii=False, indent=2), encoding="utf-8")
    history.append(event)
    history_path.write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
    append_suggestion(
        app.ROOT_DIR,
        {
            "created_at": timestamp,
            "category": "模型实验",
            "priority": "P0",
            "status": "已完成",
            "text": f"完成 Second-Life 低学习率迁移校准试验：{promotion_status}，记录为 {event_id}。",
            "source": "迁移校准自动记录",
            "dedupe_key": event_id,
        },
    )
    append_suggestion(
        app.ROOT_DIR,
        {
            "created_at": timestamp,
            "category": "模型实验",
            "priority": "P1",
            "status": "待执行",
            "text": "基于本次迁移校准结果，下一步尝试按数据源/健康阶段分组校准，并加入分 SOC 区间误差图。",
            "source": "迁移校准后建议",
            "dedupe_key": f"{event_id}-segmented-calibration-next",
        },
    )
    return event


if __name__ == "__main__":
    print(json.dumps(run_transfer_calibration(), ensure_ascii=False, indent=2))
