from __future__ import annotations

import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


INK = "#102A32"
MUTED = "#526A70"
TEAL = "#138A77"
CYAN = "#20BFA8"
GOLD = "#D7A234"
PALE = "#E9F5F2"
GRID = "#D6E3E1"
NAVY = "#183B4B"


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        Path("C:/Windows/Fonts/msyhbd.ttc" if bold else "C:/Windows/Fonts/msyh.ttc"),
        Path("C:/Windows/Fonts/simhei.ttf"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return ImageFont.truetype(str(candidate), size=size)
    return ImageFont.load_default()


def _num(value: Any, digits: int = 3) -> str:
    if value is None:
        return "--"
    return f"{float(value):.{digits}f}"


def _event_analysis(event: dict[str, Any]) -> None:
    if event["type"] == "bidirectional_comparison":
        ordered = sorted(event["experiments"], key=lambda item: item["score"])
        winner, other = ordered[0], ordered[1]
        reduction = (other["score"] - winner["score"]) / max(other["score"], 1e-12) * 100.0
        event["summary"] = (
            f"{winner['label']} 的综合代理 RMSE 为 {_num(winner['score'])}，"
            f"较反向方案 {_num(other['score'])} 下降 {reduction:.1f}%。"
            f"当前选择 {event['champion']['train_sources'][0]} 作为冠军训练基线。"
        )
        event["interpretation"] = (
            "两组 MAT 文件均缺少独立 SOC/SOH 真值，本次结论表示跨数据集物理代理序列的迁移一致性更稳定，"
            "并不等同于正式预测精度已经达到该数值。"
        )
        event["next_steps"] = [
            "P0：补充带逐点 SOC 真值和循环容量衰减 SOH 真值的独立验证数据，替换代理评价。",
            "P1：加入不同温度、倍率和老化阶段的 LFP 数据，检查冠军模型的工况迁移稳定性。",
            "P2：在具有真值的验证集上重新标定 LSTM/Transformer 融合权重，并与单模型基线对照。",
        ]
    else:
        metrics = event.get("metrics") or {}
        soc = metrics.get("soc", {})
        soh = metrics.get("soh", {})
        event["summary"] = (
            f"本次训练完成。验证集 SOC RMSE 为 {_num(soc.get('rmse'))}% ，"
            f"SOH RMSE 为 {_num(soh.get('rmse'))}% 。"
        )
        event["interpretation"] = event.get("metric_note", "应继续通过独立验证集观察泛化效果。")
        event["next_steps"] = [
            "P0：确认验证集含独立真值标签，确保指标可作为正式结果。",
            "P1：观察下一次训练与本次 RMSE 的变化，避免仅依赖训练损失选择模型。",
        ]


def _new_canvas(title: str, subtitle: str) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    image = Image.new("RGB", (1600, 900), "#F7FBFA")
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, 1600, 114), fill=NAVY)
    draw.text((65, 32), title, font=_font(34, True), fill="white")
    draw.text((68, 126), subtitle, font=_font(19), fill=MUTED)
    return image, draw


def _metrics_chart(event: dict[str, Any], target: Path) -> None:
    image, draw = _new_canvas("双向训练 / 检验结果对比", "代理 RMSE 越低，表示跨数据集迁移一致性越好")
    experiments = event["experiments"]
    values = [value for item in experiments for value in (item["soc_rmse"], item["soh_rmse"])]
    ceiling = max(values + [1.0]) * 1.22
    x0, y0, w, h = 130, 250, 1320, 470
    for i in range(6):
        y = y0 + h - i * h / 5
        draw.line((x0, y, x0 + w, y), fill=GRID, width=2)
        draw.text((55, y - 13), f"{ceiling * i / 5:.1f}", font=_font(17), fill=MUTED)
    colors = [TEAL, GOLD]
    labels = ["SOC RMSE", "SOH RMSE"]
    for group, item in enumerate(experiments):
        group_x = x0 + 220 + group * 570
        winner = item["label"] == event["champion"]["label"]
        if winner:
            draw.rounded_rectangle((group_x - 55, 200, group_x + 342, 790), 20, outline=GOLD, width=4, fill="#FFF9EA")
            draw.text((group_x + 208, 216), "冠军", font=_font(20, True), fill=GOLD)
        for index, value in enumerate((item["soc_rmse"], item["soh_rmse"])):
            bx = group_x + index * 142
            bh = h * value / ceiling
            top = y0 + h - bh
            draw.rounded_rectangle((bx, top, bx + 92, y0 + h), 10, fill=colors[index])
            draw.text((bx + 5, top - 36), f"{value:.2f}%", font=_font(21, True), fill=INK)
            draw.text((bx - 6, y0 + h + 18), labels[index], font=_font(16), fill=MUTED)
        draw.text((group_x - 44, 755), item["label"], font=_font(19, True), fill=INK)
        draw.text((group_x - 44, 804), f"综合 RMSE: {item['score']:.3f}", font=_font(20, True), fill=TEAL if winner else MUTED)
    image.save(target)


def _line(draw: ImageDraw.ImageDraw, values: list[float], box: tuple[int, int, int, int], color: str) -> None:
    if not values:
        return
    x0, y0, x1, y1 = box
    low, high = min(values), max(values)
    span = max(high - low, 1e-9)
    points = [
        (x0 + int(index * (x1 - x0) / max(1, len(values) - 1)), y1 - int((value - low) / span * (y1 - y0)))
        for index, value in enumerate(values)
    ]
    draw.line(points, fill=color, width=4, joint="curve")
    draw.text((x0, y0 - 34), f"范围 {low:.3f} - {high:.3f}", font=_font(16), fill=MUTED)


def _profile_chart(event: dict[str, Any], target: Path) -> None:
    validation_name = event["champion"]["validation_sources"][0]
    image, draw = _new_canvas("冠军方案留出数据画像", f"验证数据：{validation_name} / 展示用于检验的物理量轨迹")
    series = event["champion"].get("validation_series") or {}
    voltage = [float(v) for v in series.get("voltage_v", [])]
    soc = [float(v) for v in series.get("soc_curve", [])]
    panels = [
        ("电压轨迹 V", voltage, (150, 275, 1450, 450), TEAL),
        ("物理代理 SOC %", soc, (150, 590, 1450, 765), GOLD),
    ]
    for title, values, box, color in panels:
        x0, y0, x1, y1 = box
        draw.text((x0, y0 - 72), title, font=_font(22, True), fill=INK)
        draw.rectangle(box, fill="white", outline=GRID, width=2)
        for i in range(1, 4):
            y = y0 + int((y1 - y0) * i / 4)
            draw.line((x0, y, x1, y), fill=GRID, width=1)
        _line(draw, values, box, color)
    draw.text((150, 822), "说明：该 SOC 曲线为无真值阶段的物理代理序列，用于模型方向比较，不代表标定真值。", font=_font(18), fill=MUTED)
    image.save(target)


def _standard_metrics_chart(event: dict[str, Any], target: Path) -> None:
    image, draw = _new_canvas("本次训练指标概览", event["title"])
    metrics = event.get("metrics") or {}
    values = [
        ("SOC RMSE", (metrics.get("soc") or {}).get("rmse"), TEAL),
        ("SOH RMSE", (metrics.get("soh") or {}).get("rmse"), GOLD),
    ]
    available = [float(value) for _, value, _ in values if value is not None]
    if not available:
        loss = float((event.get("model_info") or {}).get("ensemble_loss", 0.0))
        draw.rounded_rectangle((180, 295, 1420, 535), 18, fill=PALE)
        draw.text((240, 355), "未提供独立验证指标", font=_font(34, True), fill=INK)
        draw.text((240, 427), f"训练融合损失：{loss:.6f}", font=_font(28), fill=TEAL)
        draw.text((180, 645), "请在下一轮补充独立验证集，使训练日志记录可比较的泛化误差。", font=_font(22), fill=MUTED)
        image.save(target)
        return
    ceiling = max(available + [1.0]) * 1.25
    x0, y0, x1, y1 = 250, 265, 1340, 700
    for i in range(5):
        y = y1 - int((y1 - y0) * i / 4)
        draw.line((x0, y, x1, y), fill=GRID, width=2)
        draw.text((160, y - 12), f"{ceiling * i / 4:.2f}", font=_font(18), fill=MUTED)
    for index, (label, value, color) in enumerate(values):
        if value is None:
            continue
        bx = 435 + index * 410
        top = y1 - int(float(value) / ceiling * (y1 - y0))
        draw.rounded_rectangle((bx, top, bx + 165, y1), 12, fill=color)
        draw.text((bx + 15, top - 42), f"{float(value):.3f}%", font=_font(26, True), fill=INK)
        draw.text((bx + 14, y1 + 22), label, font=_font(21, True), fill=MUTED)
    image.save(target)


def _history_chart(history: list[dict[str, Any]], target: Path) -> None:
    image, draw = _new_canvas("训练历史与优化提醒", "综合代理 RMSE 历史趋势 / 后续有正式真值时将切换为独立验证 RMSE")
    events = [item for item in history if item["type"] == "bidirectional_comparison"]
    x0, y0, x1, y1 = 180, 290, 1430, 680
    draw.rectangle((x0, y0, x1, y1), fill="white", outline=GRID, width=2)
    scores = [item["champion"]["score"] for item in events] or [0]
    ceiling = max(scores + [1.0]) * 1.25
    for i in range(5):
        y = y1 - int((y1 - y0) * i / 4)
        draw.line((x0, y, x1, y), fill=GRID, width=1)
        draw.text((92, y - 12), f"{ceiling * i / 4:.2f}", font=_font(17), fill=MUTED)
    if events:
        gap = (x1 - x0) / max(1, len(events))
        for idx, item in enumerate(events):
            score = item["champion"]["score"]
            bx = x0 + int(gap * idx + gap * 0.25)
            bw = int(gap * 0.5)
            top = y1 - int(score / ceiling * (y1 - y0))
            draw.rounded_rectangle((bx, top, bx + bw, y1), 10, fill=TEAL)
            draw.text((bx, top - 38), f"{score:.3f}", font=_font(21, True), fill=INK)
            draw.text((bx, y1 + 20), item["event_id"], font=_font(16), fill=MUTED)
    draw.rounded_rectangle((180, 750, 1430, 836), 12, fill=PALE)
    draw.text((207, 780), "当前首要方向：获得逐点 SOC/SOH 真值验证集，将代理一致性比较升级为正式精度评估。", font=_font(20, True), fill=INK)
    image.save(target)


def _set_font(run: Any, font_name: str = "Microsoft YaHei", size: float | None = None, color: str | None = None, bold: bool | None = None) -> None:
    run.font.name = font_name
    run._element.get_or_add_rPr().rFonts.set(qn("w:ascii"), font_name)
    run._element.get_or_add_rPr().rFonts.set(qn("w:hAnsi"), font_name)
    run._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), font_name)
    if size is not None:
        run.font.size = Pt(size)
    if color:
        run.font.color.rgb = RGBColor.from_string(color.lstrip("#"))
    if bold is not None:
        run.bold = bold


def _shade(cell: Any, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd")) or OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill.lstrip("#"))
    tc_pr.append(shd)


def _table_geometry(table: Any, widths: list[int]) -> None:
    table.autofit = False
    tbl_pr = table._tbl.tblPr
    layout = OxmlElement("w:tblLayout")
    layout.set(qn("w:type"), "fixed")
    tbl_pr.append(layout)
    tbl_w = OxmlElement("w:tblW")
    tbl_w.set(qn("w:type"), "dxa")
    tbl_w.set(qn("w:w"), str(sum(widths)))
    tbl_pr.append(tbl_w)
    tbl_ind = OxmlElement("w:tblInd")
    tbl_ind.set(qn("w:type"), "dxa")
    tbl_ind.set(qn("w:w"), "120")
    tbl_pr.append(tbl_ind)
    for row in table.rows:
        for idx, cell in enumerate(row.cells):
            cell.width = Inches(widths[idx] / 1440)
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            tc_pr = cell._tc.get_or_add_tcPr()
            margins = OxmlElement("w:tcMar")
            for side, value in (("top", 80), ("bottom", 80), ("start", 120), ("end", 120)):
                margin = OxmlElement(f"w:{side}")
                margin.set(qn("w:w"), str(value))
                margin.set(qn("w:type"), "dxa")
                margins.append(margin)
            tc_pr.append(margins)


def _cell_text(cell: Any, text: str, bold: bool = False, color: str = INK) -> None:
    paragraph = cell.paragraphs[0]
    paragraph.paragraph_format.space_after = Pt(0)
    paragraph.paragraph_format.line_spacing = 1.1
    run = paragraph.add_run(text)
    _set_font(run, size=9.5, color=color, bold=bold)


def _setup_doc(document: Document) -> None:
    section = document.sections[0]
    section.page_width = Inches(8.5)
    section.page_height = Inches(11)
    section.top_margin = Inches(0.82)
    section.bottom_margin = Inches(0.76)
    section.left_margin = Inches(1.0)
    section.right_margin = Inches(1.0)
    section.header_distance = Inches(0.492)
    section.footer_distance = Inches(0.492)
    styles = document.styles
    for name, size, color, before, after in (
        ("Normal", 10.5, INK, 0, 6),
        ("Heading 1", 16, TEAL, 16, 8),
        ("Heading 2", 13, TEAL, 12, 6),
        ("Heading 3", 11, NAVY, 8, 4),
    ):
        style = styles[name]
        style.font.name = "Microsoft YaHei"
        style.font.size = Pt(size)
        style.font.color.rgb = RGBColor.from_string(color.lstrip("#"))
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(after)
        style.paragraph_format.line_spacing = 1.18
    header = section.header.paragraphs[0]
    header.text = "LFP SOC / SOH 预测系统  |  模型训练记录"
    _set_font(header.runs[0], size=9, color=MUTED, bold=True)
    header.paragraph_format.space_after = Pt(3)
    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    run = footer.add_run("训练日志  |  自动归档文档")
    _set_font(run, size=8.5, color=MUTED)


def _add_paragraph(document: Document, text: str, bold_label: str | None = None) -> None:
    paragraph = document.add_paragraph()
    if bold_label:
        label = paragraph.add_run(bold_label)
        _set_font(label, size=10.5, color=INK, bold=True)
    run = paragraph.add_run(text)
    _set_font(run, size=10.5, color=INK)


def _build_docx(history: list[dict[str, Any]], target: Path) -> None:
    document = Document()
    _setup_doc(document)
    latest_champion = next(
        (
            event["champion"]["train_sources"][0]
            for event in reversed(history)
            if event.get("champion", {}).get("train_sources")
        ),
        "--",
    )
    kicker = document.add_paragraph()
    kicker.paragraph_format.space_after = Pt(4)
    run = kicker.add_run("TRAINING JOURNAL / LFP BATTERY INTELLIGENCE")
    _set_font(run, size=9.5, color=GOLD, bold=True)
    title = document.add_paragraph()
    title.paragraph_format.space_after = Pt(5)
    run = title.add_run("SOC / SOH 模型训练日志")
    _set_font(run, size=25, color=NAVY, bold=True)
    subtitle = document.add_paragraph()
    subtitle.paragraph_format.space_after = Pt(14)
    run = subtitle.add_run("LSTM + Transformer 混合模型 | 数据划分、检验结果与优化方向归档")
    _set_font(run, size=11.5, color=MUTED)
    meta = document.add_table(rows=2, cols=2)
    _table_geometry(meta, [2200, 7160])
    meta.style = "Table Grid"
    for cell, label, value in (
        (meta.cell(0, 0), "记录起始", history[0]["timestamp"][:10]),
        (meta.cell(0, 1), "累计训练事件", str(len(history))),
        (meta.cell(1, 0), "当前冠军", latest_champion),
        (meta.cell(1, 1), "评价状态", "代理一致性评价；待接入独立 SOC/SOH 真值"),
    ):
        _shade(cell, PALE if cell in (meta.cell(0, 0), meta.cell(1, 0)) else "#FFFFFF")
        _cell_text(cell, f"{label}：{value}", bold=cell in (meta.cell(0, 0), meta.cell(1, 0)))
    document.add_paragraph()
    history_figure = Path(history[-1].get("history_figure", ""))
    if history_figure.exists():
        document.add_heading("训练历史总览", level=1)
        document.add_picture(str(history_figure), width=Inches(6.25))
        caption = document.add_paragraph("训练历史趋势与当前首要优化提醒")
        caption.alignment = WD_ALIGN_PARAGRAPH.CENTER
        caption.paragraph_format.space_after = Pt(10)
        _set_font(caption.runs[0], size=9, color=MUTED)
    for event_index, event in enumerate(reversed(history)):
        document.add_heading(f"{event['event_id']}  {event['title']}", level=1)
        info = document.add_table(rows=3, cols=2)
        _table_geometry(info, [2500, 6860])
        info.style = "Table Grid"
        details = [
            ("训练时间", event["timestamp"]),
            ("训练数据", ", ".join(event.get("train_sources", event.get("champion", {}).get("train_sources", [])))),
            ("检验数据", ", ".join(event.get("validation_sources", event.get("champion", {}).get("validation_sources", [])))),
        ]
        for row, (label, value) in enumerate(details):
            _shade(info.cell(row, 0), PALE)
            _cell_text(info.cell(row, 0), label, bold=True)
            _cell_text(info.cell(row, 1), value)
        document.add_heading("训练后简述", level=2)
        _add_paragraph(document, event["summary"])
        _add_paragraph(document, event["interpretation"], bold_label="结论边界：")
        if event["type"] == "bidirectional_comparison":
            document.add_heading("结果指标", level=2)
            table = document.add_table(rows=1, cols=4)
            _table_geometry(table, [3300, 1900, 1900, 2260])
            table.style = "Table Grid"
            for cell, text in zip(table.rows[0].cells, ["训练 / 检验方向", "SOC RMSE", "SOH RMSE", "综合 RMSE"]):
                _shade(cell, NAVY)
                _cell_text(cell, text, bold=True, color="#FFFFFF")
            for item in event["experiments"]:
                cells = table.add_row().cells
                values = [item["label"], f"{item['soc_rmse']:.3f}%", f"{item['soh_rmse']:.3f}%", f"{item['score']:.3f}"]
                for cell, text in zip(cells, values):
                    _cell_text(cell, text, bold=item["label"] == event["champion"]["label"])
                    if item["label"] == event["champion"]["label"]:
                        _shade(cell, "#FFF5DB")
        figures = event.get("figures", [])
        if figures:
            document.add_heading("可视化结果", level=2)
            for figure in figures:
                path = Path(figure)
                if path.exists():
                    document.add_picture(str(path), width=Inches(6.25))
                    caption = document.add_paragraph(path.stem.replace("_", " "))
                    caption.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    caption.paragraph_format.space_after = Pt(8)
                    _set_font(caption.runs[0], size=9, color=MUTED)
        document.add_heading("下一轮优化方向", level=2)
        tasks = document.add_table(rows=1, cols=2)
        _table_geometry(tasks, [1100, 8260])
        tasks.style = "Table Grid"
        for cell, text in zip(tasks.rows[0].cells, ["优先级", "行动建议"]):
            _shade(cell, NAVY)
            _cell_text(cell, text, bold=True, color="#FFFFFF")
        for item in event["next_steps"]:
            priority, action = item.split("：", 1)
            cells = tasks.add_row().cells
            _shade(cells[0], PALE)
            _cell_text(cells[0], priority, bold=True, color=TEAL)
            _cell_text(cells[1], action)
        if event_index != len(history) - 1:
            document.add_section(WD_SECTION.NEW_PAGE)
    document.save(target)


def _write_markdown(history: list[dict[str, Any]], target: Path) -> None:
    lines = [
        "# SOC / SOH 模型训练日志",
        "",
        "本日志由 MVP 系统在每一次明确训练后自动更新。代理指标不替代含独立真值的正式指标。",
        "",
    ]
    for event in reversed(history):
        lines.extend([f"## {event['event_id']} {event['title']}", "", f"- 时间：{event['timestamp']}"])
        lines.append(f"- 简述：{event['summary']}")
        lines.append(f"- 边界：{event['interpretation']}")
        if event["type"] == "bidirectional_comparison":
            lines.extend(["", "| 训练 / 检验方向 | SOC RMSE | SOH RMSE | 综合 RMSE |", "| --- | ---: | ---: | ---: |"])
            for item in event["experiments"]:
                lines.append(f"| {item['label']} | {item['soc_rmse']:.3f}% | {item['soh_rmse']:.3f}% | {item['score']:.3f} |")
        lines.extend(["", "优化方向："])
        for item in event["next_steps"]:
            lines.append(f"- {item}")
        lines.append("")
    target.write_text("\n".join(lines), encoding="utf-8")


def publish_training_event(workspace: str | Path, event: dict[str, Any]) -> dict[str, Any]:
    workspace = Path(workspace)
    log_dir = workspace / "training_log"
    figure_dir = log_dir / "figures"
    record_dir = log_dir / "records"
    render_dir = log_dir / "docx_render"
    for directory in (log_dir, figure_dir, record_dir, render_dir):
        directory.mkdir(parents=True, exist_ok=True)
    history_path = log_dir / "training_history.json"
    history = json.loads(history_path.read_text(encoding="utf-8")) if history_path.exists() else []
    event = dict(event)
    timestamp = event.get("timestamp") or datetime.now().isoformat(timespec="seconds")
    event["timestamp"] = timestamp
    event["event_id"] = f"TRN-{timestamp[:10].replace('-', '')}-{len(history) + 1:03d}"
    _event_analysis(event)
    figures: list[str] = []
    if event["type"] == "bidirectional_comparison":
        metrics_figure = figure_dir / f"{event['event_id']}_metrics_comparison.png"
        profile_figure = figure_dir / f"{event['event_id']}_champion_validation_profile.png"
        _metrics_chart(event, metrics_figure)
        _profile_chart(event, profile_figure)
        figures.extend([str(metrics_figure), str(profile_figure)])
    else:
        metrics_figure = figure_dir / f"{event['event_id']}_metrics_overview.png"
        _standard_metrics_chart(event, metrics_figure)
        figures.append(str(metrics_figure))
    event["figures"] = figures
    history.append(event)
    history_figure = figure_dir / "training_history_overview.png"
    _history_chart(history, history_figure)
    event["history_figure"] = str(history_figure)
    history[-1] = event
    history_path.write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
    record_path = record_dir / f"{event['event_id']}.json"
    record_path.write_text(json.dumps(event, ensure_ascii=False, indent=2), encoding="utf-8")
    markdown_path = log_dir / "TRAINING_LOG.md"
    _write_markdown(history, markdown_path)
    docx_path = log_dir / "SOC_SOH_模型训练日志.docx"
    _build_docx(history, docx_path)
    from tools.development_log import append_training_recommendations

    development_suggestions = append_training_recommendations(workspace, event)
    return {
        "event_id": event["event_id"],
        "record_path": str(record_path),
        "history_path": str(history_path),
        "markdown_path": str(markdown_path),
        "docx_path": str(docx_path),
        "figures": figures + [str(history_figure)],
        "render_dir": str(render_dir),
        "development_suggestions": development_suggestions,
    }
