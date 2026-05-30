# Second-Life 低学习率迁移校准记录

- 事件编号：TRF-20260529-001
- 时间：2026-05-29T17:48:24
- 训练补充文件：36 个
- 候选模型：`C:\Users\Lenovo\Documents\predication_battery_soc and soh\models\champion_lstm_transformer_transfer_secondlife.npz`
- 晋级状态：可晋级为新冠军

## 迁移校准参数

| 目标 | a | b |
| --- | ---: | ---: |
| SOC | 1.006178 | 0.013398 |
| SOH | 0.941063 | -0.061698 |

## 实际验证结果

| 验证集 | 模型 | SOC MAE | SOC RMSE | SOH MAE | SOH RMSE | 综合 RMSE |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| UConn-ISU-ILCC | 旧冠军 | 24.729% | 28.579% | 16.813% | 16.817% | 22.698 |
| UConn-ISU-ILCC | 迁移候选 | 24.696% | 28.515% | 5.013% | 5.028% | 16.772 |
| MathWorks Second-Life | 旧冠军 | 24.582% | 28.416% | 40.837% | 40.982% | 34.699 |
| MathWorks Second-Life | 迁移候选 | 24.539% | 28.333% | 29.037% | 29.241% | 28.787 |
| Combined A-grade | 旧冠军 | 24.624% | 28.463% | 33.973% | 35.784% | 32.123 |
| Combined A-grade | 迁移候选 | 24.584% | 28.385% | 22.173% | 24.859% | 26.622 |

## 结论

迁移候选在综合 A 级验证集上达到晋级阈值，可进入冠军替换审核。

## 下一步

- 若候选未晋级，继续尝试更小 distillation_strength 网格或按数据源分组校准，而不是直接全量重训。
- 下一轮正式训练应输出分 SOC 区间与分 SOH 区间误差，定位 LFP 平台区和重度衰减段的主要误差。
- 若综合 A 级指标稳定改善，再考虑开放 LSTM 输出层或 Transformer head 做低学习率微调。