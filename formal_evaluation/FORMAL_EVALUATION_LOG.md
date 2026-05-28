# A 级独立验证正式评估日志

## FEV-20260528-001 UConn-ISU-ILCC 首批 A 级独立验证正式评估

- 时间：2026-05-28T19:18:50
- 验证集：validation_uconn_isu_ilcc_cell_02_rpt034_A_reference.csv, validation_uconn_isu_ilcc_cell_03_rpt037_A_reference.csv
- 说明：本次验证集含逐点 SOC 与循环 SOH 真值，属于可报告的正式独立验证；训练源仍主要来自代理标签，结果用于暴露当前模型跨数据集迁移差距。

| 模型 | SOC MAE | SOC RMSE | SOC R2 | SOH MAE | SOH RMSE | SOH R2 | 综合 RMSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Saved Champion Ensemble | 24.729% | 28.579% | -0.006 | 16.813% | 16.817% | -1906.849 | 22.698 |
| Retrained Transformer | 24.729% | 28.579% | -0.006 | 16.813% | 16.817% | -1906.914 | 22.698 |
| Retrained LSTM | 27.999% | 33.767% | -0.404 | 13.637% | 13.642% | -1254.470 | 23.704 |

## 下一步建议

- P0：用 A 级验证集进行校准/迁移学习，降低 SOC 跨域误差。
- P1：追加 cell_04 至 cell_08，验证不同循环工况下指标是否稳定。
- P1：增加 SOC 分段误差与 SOH 健康阶段误差，定位 LFP 平台区间误差来源。