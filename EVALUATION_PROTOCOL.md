# SOC / SOH 数据划分与评价协议

## 数据角色

| 数据角色 | 用途 | 是否参与模型拟合 | 是否参与标定 | 是否出正式指标 |
| --- | --- | --- | --- | --- |
| 训练集 `train` | 学习 LSTM + Transformer 参数 | 是 | 是 | 否 |
| 验证集 `validation` | 独立检验泛化能力 | 否 | 否 | 具备真值标签时是 |
| 预测集 `prediction` | 输出未知样本 SOC/SOH | 否 | 否 | 否 |

上传后产生的标准化数据存放在 `processed_data/`，文件名前缀为
`train_`、`validation_`、`prediction_`，`manifest.json` 保存每份数据的角色及标签来源。

## 正式评价指标

对验证集中带独立真值标签的序列窗口，分别计算 SOC 和 SOH：

- `MAE = mean(|y_pred - y_true|)`，单位为百分点。
- `RMSE = sqrt(mean((y_pred - y_true)^2))`，单位为百分点。
- `R2 = 1 - sum((y_true - y_pred)^2) / sum((y_true - mean(y_true))^2)`。
- `MaxAE = max(|y_pred - y_true|)`，单位为百分点。

当验证真值没有变化时，`R2` 无定义，系统显示 `--`，仍可报告 MAE、RMSE 和 MaxAE。

## 标签资格

- 逐时刻 `SOC` / `SOH` 列属于正式真值，验证集同时包含两者时，看板标记为“正式验证就绪”。
- 文件名中的 `50SOC` 等起始工况标签可用于 SOC 辅助检验，但不能替代逐时刻 SOC 真值。
- 由容量 Q、额定容量、积分电流或 LFP 电压曲线推算的 SOH/SOC 属于代理标签，只用于流程调试和预实验比较，不作为最终竞赛精度结论。

## 防止数据泄漏

标准化均值和标准差、模型参数、LSTM/Transformer 融合权重及线性标定器均只由训练集生成。验证集与预测集只使用训练阶段冻结的处理结果进行推理。
