# 磷酸铁锂电池 SOC / SOH 预测 MVP

这是一个面向混动动力系统汽车磷酸铁锂电池 SOC 与 SOH 预测的轻量 MVP。

## 功能

- 支持上传 `.xlsx`、`.csv`、MATLAB v5 `.mat`。
- 自动识别时间、电流/载荷、电压、温度、容量 `Q` 等序列特征。
- 从文件名中提取 `50SOC`、`80SOC` 等 SOC 标签。
- 使用 `numpy` 实现 `LSTM + Transformer Encoder` 融合模型。
- Transformer 负责提取全局注意力特征，LSTM 负责捕捉局部时序变化，最终按训练误差自动加权融合。
- 对 NASA Battery Dataset 这类复杂循环 `.mat`，系统会解析 `cycle` 结构，并依据 LFP 典型 2.65-3.65V 工作区间与 3.0-3.45V 平台特征筛选有效片段。
- 对长循环老化数据，系统抽取早期、中期、后期代表性放电循环，用容量标签增强 SOH 训练。
- 对缺少 SOC 的文件，自动计算物理派生量并估算 SOC。
- 支持训练集、验证集与预测集分区，提供双向选优、冠军模型与训练日志归档。
- 输出电压/温度曲线、SOC/SOH 预测对比和文件级摘要表。

## 启动

```powershell
& 'C:\Users\Lenovo\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe' -B app.py
```

打开：

```text
http://127.0.0.1:8001
```

`8000` 已作为旧版入口停用。应用默认启动在 `8001`，避免同时运行的新旧界面造成误用。

## 自动计算公式

系统会在读取原始文件后生成统一标准列：

- `dt_s`：相邻采样时间间隔
- `power_w = voltage_v * current_a`
- `energy_wh = cumulative(power_w * dt_s / 3600)`
- `delta_charge_ah = current_a * dt_s / 3600`
- `coulomb_count_ah = cumulative(delta_charge_ah)`
- `c_rate = current_a / nominal_capacity_ah`
- `soc_coulomb_pct`：库仑计量 SOC
- `soc_voltage_pct`：LFP 电压-SOC 辅助估计
- `soc_estimated_pct`：最终 SOC 估计
- `soh_estimated_pct = usable_capacity_ah / nominal_capacity_ah * 100`
- `internal_resistance_est_mohm ~= abs(dV / dI) * 1000`

SOC 优先级：

1. 文件或数据中已有 SOC 标签时，优先使用真实 SOC。
2. 完整充放电曲线优先使用库仑计量。
3. 没有容量曲线时，使用 LFP 电压平台辅助估算。

## 标准化数据输出

每次训练或预测后，系统会把处理后的数据保存到：

```text
processed_data/
```

每个源文件会生成一个：

```text
*_standardized.csv
```

同时生成：

```text
processed_data/manifest.json
```

这些标准化 CSV 可作为后续模型训练、检查、汇报和论文图表的数据来源。

## 数据约定

推荐文件列名包含以下关键词：

- 时间：`time` 或 `reltime`
- 电流/载荷：`current`、`curr` 或 `load`
- 电压：`voltage`、`volt` 或 `V`
- 温度：`[C]`、`temp`、`function` 或 `max`
- 容量：`capacity`、`charge` 或 `Q`

文件名推荐包含 SOC 标签，例如：

```text
OE-LFP10Ah-40SOC-cell7.xlsx
```

## SOH 说明

当前系统对 SOH 采用分层策略：优先使用文件名容量或容量 `Q` 的可用容量估计；如果文件缺少额定容量和循环老化标签，则显示容量健康指数基线。

比赛增强版建议继续加入循环次数、实测放电容量、内阻/阻抗、标定 SOH、工况温度和倍率数据。
