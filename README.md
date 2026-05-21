# 磷酸铁锂电池 SOC / SOH 预测 MVP

这是一个面向“混动动力系统汽车磷酸铁锂电池 SOC 和 SOH 精准预测”的轻量 MVP。

## 功能

- 支持上传 `.xlsx`、`.csv`、MATLAB v5 `.mat`。
- 自动识别时间、电流/载荷、电压、温度、容量 `Q` 列。
- 从文件名中提取 `50SOC`、`80SOC` 等 SOC 标签。
- 使用纯 `numpy` 实现的小型 LSTM 回归器训练 SOC / SOH。
- 提供成都地标风格背景、熊猫和银杏元素的 Web 看板。
- 输出电压/温度曲线、SOC/SOH 预测对比和文件级摘要表。

## 启动

```powershell
& 'C:\Users\Lenovo\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe' app.py
```

打开：

```text
http://127.0.0.1:8000
```

## 数据约定

推荐文件列名包含以下关键词：

- 时间：`time` 或 `reltime`
- 载荷：`load`
- 电压：`voltage` 或 `volt`
- 温度：`[C]`、`temp`、`function` 或 `max`

文件名推荐包含 SOC 标签，例如：

```text
LFP_15Ah_80SOC__cell1_MAX_2.xlsx
```

## SOH 说明

当前系统对 SOH 采用分层策略：优先使用文件名容量或容量 `Q` 的可用容量估计；如果文件缺少额定容量和循环老化标签，则显示容量健康指数基线。比赛增强版建议加入：

- 循环次数
- 实测放电容量
- 内阻/欧姆阻抗
- 标定 SOH
- 工况温度和倍率

接入这些数据后，可以把 `infer_soh` 和训练标签替换成真实 SOH。
