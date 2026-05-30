# TRF-20260529-001 Second-Life 低学习率迁移校准

时间：2026-05-29T17:48:24

## 本次 Action

本次没有全量重训 LSTM/Transformer 主体，而是在当前冠军模型基础上增加 Second-Life 迁移校准层。训练只使用 `second_life_split/train` 中的 36 个 A 级参考标签文件，验证集仍保持完全隔离。

该 action 的重要性在于：它用真实逐点 SOC/SOH 标签修正当前冠军模型在老化电芯和跨数据源场景下的系统性偏差，同时通过旧模型保持项避免新数据覆盖旧模型已经学到的 LFP 基础充放电规律。

候选模型文件：

- `models/champion_lstm_transformer_transfer_secondlife.npz`
- `models/champion_lstm_transformer_transfer_secondlife_metadata.json`

详细记录：

- `transfer_calibration/TRANSFER_CALIBRATION_LOG.md`
- `transfer_calibration/records/TRF-20260529-001.json`
- `transfer_calibration/figures/TRF-20260529-001_transfer_calibration_metrics.png`

## 校准参数

| 目标 | a | b |
| --- | ---: | ---: |
| SOC | 1.006178 | 0.013398 |
| SOH | 0.941063 | -0.061698 |

## 实际验证效果

| 验证集 | 模型 | SOC MAE | SOC RMSE | SOH MAE | SOH RMSE | 综合 RMSE |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| UConn-ISU-ILCC | 旧冠军 | 24.729% | 28.579% | 16.813% | 16.817% | 22.698 |
| UConn-ISU-ILCC | 迁移候选 | 24.696% | 28.515% | 5.013% | 5.028% | 16.772 |
| MathWorks Second-Life | 旧冠军 | 24.582% | 28.416% | 40.837% | 40.982% | 34.699 |
| MathWorks Second-Life | 迁移候选 | 24.539% | 28.333% | 29.037% | 29.241% | 28.787 |
| Combined A-grade | 旧冠军 | 24.624% | 28.463% | 33.973% | 35.784% | 32.123 |
| Combined A-grade | 迁移候选 | 24.584% | 28.385% | 22.173% | 24.859% | 26.622 |

综合 A 级 RMSE 从 32.123 降至 26.622，改善约 17.1%。SOC MAE 没有恶化，SOH MAE 明显下降。

## 结论

本次候选模型达到预设晋级阈值，可进入冠军替换审核。但由于它主要改善 SOH，SOC 仍存在约 24.6% MAE，暂时建议先作为候选模型保留，在下一轮补充分段误差分析后再决定是否正式覆盖冠军模型。

## 下一步优化方向

1. 输出分 SOC 区间误差，重点检查 LFP 20%-80% 平台区。
2. 输出分 SOH 区间误差，判断中后期衰减段是否稳定改善。
3. 尝试按数据源分组校准，分别比较 UConn、MathWorks 与综合指标。
4. 若下一轮仍稳定改善，再开放 LSTM 输出层或 Transformer head 做更细的低学习率微调。
