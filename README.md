# 磷酸铁锂电池 SOC / SOH 预测 MVP

这是一个面向混动动力系统汽车磷酸铁锂电池 SOC 与 SOH 预测的轻量 MVP。

## 功能

- 支持上传 `.xlsx`、`.csv`、MATLAB v5 `.mat`。
- 自动识别时间、电流/载荷、电压、温度、容量 `Q` 等序列特征。
- 从文件名中提取 `50SOC`、`80SOC` 等 SOC 标签。
- 使用 `numpy` 实现 `LSTM + Transformer Encoder` 融合模型。
- Transformer 负责提取全局注意力特征，LSTM 负责捕捉局部时序变化，最终按训练误差自动加权融合。
- 输出电压/温度曲线、SOC/SOH 预测对比和文件级摘要表。

## 启动

```powershell
& 'C:\Users\Lenovo\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe' -B app.py
```

打开：

```text
http://127.0.0.1:8000
```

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
