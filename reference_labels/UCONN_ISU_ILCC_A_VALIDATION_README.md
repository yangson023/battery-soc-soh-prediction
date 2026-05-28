# UConn-ISU-ILCC 首批 A 级独立验证集

生成时间：2026-05-28T19:06:28

数据来源：`C:\Users\Lenovo\Desktop\battery_dataset_collection\rpt_data.zip`

来源数据集：UConn-ISU-ILCC LFP/Gr Battery Aging Dataset

## 选取原则

- 仅选取从未参与当前模型训练的独立 LFP 电芯。
- 选择 `cell_02` 与 `cell_03` 作为首批独立验证电芯。
- 每节电芯使用 `RPT 0` 中容量最大的完整 `CC DChg` 放电段作为 `Q_BOL`。
- 验证轨迹选择该电芯末期 RPT 中最新的完整 `CC DChg` 放电段。
- SOC 标签由该完整放电段容量进度生成，SOH 标签由 `Q_cycle / Q_BOL * 100%` 生成。

## 输出文件

| 文件 | 电芯 | 验证 RPT | 行数 | Q_BOL (Ah) | Q_cycle (Ah) | SOH (%) | SOC 范围 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `validation_uconn_isu_ilcc_cell_02_rpt034_A_reference.csv` | cell_02 | 34 | 8697 | 1.212577 | 0.959064 | 79.093 | 100% -> 0% |
| `validation_uconn_isu_ilcc_cell_03_rpt037_A_reference.csv` | cell_03 | 37 | 8626 | 1.216445 | 0.952757 | 78.323 | 100% -> 0% |

## 系统验证

当前系统重新导入两份 CSV 后识别结果：

- `soc_source = row_label`
- `soh_source = row_label`
- 标签可信度：`A = 2`
- 正式评价状态：`formal`
- 可用于独立正式验证窗口数：98

## 重要意义

这批文件将当前 MVP 从“代理标签流程验证”推进到“有独立真值标签的正式评价”。此前模型主要依赖文件名 SOC、容量代理 SOH 或物理推算标签，适合调试和选模，但不能直接作为比赛精度结论。现在这两节 UConn RPT 电芯提供了逐点 SOC 与循环 SOH 真值，使系统能够在完全未参与训练的 LFP 电芯上计算 MAE、RMSE、R2 与最大误差，从而支撑挑战杯答辩中的正式验证论证。
