# 物理增强特征处理报告

- 生成时间：2026-05-31T22:10:23
- 处理文件数：43
- 总采样点：150867

## 已生成特征

| 特征 | 来源 | 用途 |
| --- | --- | --- |
| dv_dt_v_per_s | voltage_v 与 time_s 差分 | 捕捉 LFP 平台区细微电压动态 |
| di_dt_a_per_s | current_a 与 time_s 差分 | 识别混动脉冲电流和工况切换 |
| dt_dt_c_per_s | temperature_c 与 time_s 差分 | 反映热响应和温升速率 |
| dq_dv_ah_per_v | charge_ah 与 voltage_v 差分 | 辅助观察平台区容量-电压敏感度 |
| abs_current_a | current_a 绝对值 | 描述电流强度，不受充放电方向影响 |
| abs_power_w | power_w 绝对值 | 描述功率强度，不受能量流向影响 |

## 工程说明

- 当前冠军模型仍使用原始 5 个基础特征，避免破坏已保存权重的输入维度。
- 本次新增列作为增强 Transformer 候选和答辩可视化使用。
- dq_dv_ah_per_v 仅做轻量差分和阈值裁剪，暂不引入深度滤波。
- internal_resistance_est_mohm 保持现有轻量估计，不作为本次深度优化对象。

## 分组统计

| 数据角色 | 文件数 |
| --- | ---: |
| formal_validation | 7 |
| transfer_train | 36 |