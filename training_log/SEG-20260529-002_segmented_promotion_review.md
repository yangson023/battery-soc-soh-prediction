# SEG-20260529-002 分段误差晋级审核与冠军替换

时间：2026-05-29T17:56:51

## 审核背景

上一轮完整迁移候选虽然综合 A 级 RMSE 改善约 17.1%，但分段审核发现 SOC 在 20%-40% 平台区出现局部退化。因此本轮采用更保守的 SOH-only 迁移候选：SOC 输出保持旧冠军不变，SOH 使用 Second-Life 迁移校准层。

## 审核结果

| 指标 | 旧冠军 | SOH-only 候选 |
| --- | ---: | ---: |
| SOC MAE | 24.624% | 24.624% |
| SOC RMSE | 28.463% | 28.463% |
| SOH MAE | 33.973% | 22.173% |
| SOH RMSE | 35.784% | 24.859% |
| 综合 RMSE | 32.123 | 26.661 |

综合 RMSE 改善约 17.0%。SOC 各分段完全不恶化，SOH 在 50%-60% 与 70%-80% 两个核心衰减区间均明显改善。

## 分段结论

SOC 分段：

- 0%-20%、20%-40%、40%-60%、60%-80%、80%-100% 均保持旧冠军结果。
- 20%-80% LFP 平台区无新增退化。

SOH 分段：

- 50%-60%：RMSE 从 40.982% 降至 29.241%，改善约 28.6%。
- 70%-80%：RMSE 从 16.817% 降至 5.028%，改善约 70.1%。

## 晋级操作

SOH-only 迁移候选已晋级为当前冠军模型。旧冠军已备份：

- `models/archive/champion_lstm_transformer_before_soh_only_20260529_175820.npz`
- `models/archive/champion_metadata_before_soh_only_20260529_175820.json`

当前冠军模型：

- `models/champion_lstm_transformer.npz`
- `models/champion_metadata.json`

晋级依据：

- `transfer_calibration/segmented_analysis/records/SEG-20260529-002.json`
- `transfer_calibration/segmented_analysis/SEGMENTED_PROMOTION_REVIEW.md`

## 下一步

1. 在 MVP 首页新增当前冠军模型摘要，展示“SOH-only Second-Life transfer calibration”。
2. 继续收集 60%-70%、80%-90%、90%-100% SOH 区间的 A 级验证数据，补齐当前空白健康段。
3. 后续若再次微调 SOC，必须单独约束 20%-40% 平台区不得恶化。
