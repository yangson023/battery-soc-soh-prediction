# UConn-MathWorks Second-Life LFP/Gr 数据划分说明

生成时间：2026-05-29

最近更新：2026-05-29，已纳入重新提供的 `Batch 2 Part 3.zip`。

## 本次划分结论

这批 Second-Life 数据适合采用“部分进入训练集、部分进入 A 级独立验证集”的方案，但必须按整节电芯划分，不能把同一节电芯的早期循环放入训练、后期循环放入验证。这样可以避免模型记住单体电芯的电压平台、内阻和老化轨迹后，在验证集上产生虚高结果。

本次采用的划分如下：

| 数据角色 | 电芯 | 输出位置 | 用途 |
| --- | --- | --- | --- |
| 训练集补充 | G3C1, G5C1, G6C1, G8C1, G13C1, G15C1, G16C1, G16C3, G17C1, G17C3, G18C1, G18C3 | `second_life_split/train/` | 迁移训练、校准 SOC/SOH 退化轨迹 |
| A 级验证集 | G1C1, G11C1, G16C2, G17C2, G18C2 | `reference_labels/` | 独立正式验证，不参与训练 |

重新提供的 `Batch 2 Part 3.zip` 已确认完整，包含 G16/G17/G18 三组共 9 节电芯、318 个 cycling CSV。本次从每组中各留出一节电芯作为验证，其余电芯作为训练补充。

## 已生成文件

验证集文件：

- `reference_labels/validation_mathworks_secondlife_G1C1_cycling040_A_reference.csv`
- `reference_labels/validation_mathworks_secondlife_G11C1_cycling056_A_reference.csv`
- `reference_labels/validation_mathworks_secondlife_G16C2_cycling035_A_reference.csv`
- `reference_labels/validation_mathworks_secondlife_G17C2_cycling029_A_reference.csv`
- `reference_labels/validation_mathworks_secondlife_G18C2_cycling037_A_reference.csv`

训练补充文件：

- 共 36 个 A 级参考标签文件。
- 每节训练电芯选取早期、中期、末期 3 条完整恒流放电片段。
- 每个文件均包含 `soc_raw_pct` 与 `soh_raw_pct`，可被当前模型管线直接识别。

详细清单见：

- `second_life_split/second_life_split_manifest.json`

## 标签定义

SOC 标签：

- 从完整恒流放电容量轨迹按库仑计量生成。
- 放电起点定义为 100%，放电终点定义为 0%。
- 输出字段为 `soc_raw_pct`。

SOH 标签：

- 使用当前电芯第一条可用完整恒流放电容量作为 second-life 起始参考容量。
- 当前循环可用容量除以该参考容量得到 `soh_raw_pct`。
- 因该数据属于 second-life 数据，若没有原厂全新 BOL 容量，报告中应称为“相对二次寿命起始容量的 SOH”，不要直接表述为全生命周期绝对 SOH。

## 校验结果

当前系统管线已完成校验：

- 验证文件数：5
- 训练文件数：36
- 验证电芯：G1C1, G11C1, G16C2, G17C2, G18C2
- 训练电芯：G3C1, G5C1, G6C1, G8C1, G13C1, G15C1, G16C1, G16C3, G17C1, G17C3, G18C1, G18C3
- 训练/验证电芯交叉：无
- 标签可信度：41 个 MathWorks Second-Life 文件全部识别为 A 级
- 正式验证资格：5 个验证文件均满足正式评价要求
- 验证窗口数：245

## 对项目的重要意义

这次划分把项目从“少量真实验证样本”推进到“跨来源、跨电芯、跨组别的 A 级验证体系”。它的价值不只是增加数据量，更重要的是让模型优化方向可以被更客观地判断：

- 如果训练集指标变好但 A 级独立验证集不变好，说明模型可能过拟合。
- 如果 UConn-ISU-ILCC 与 MathWorks 两套 A 级验证集同时改善，才更能说明模型具备跨数据源迁移能力。
- Second-Life 数据能补充中后期退化段，对 SOH 学习尤其关键。
- 新增的 G16/G17/G18 组别让验证集不再只依赖早先两个 Second-Life 电芯，能更稳地观察模型是否学到了通用退化规律。

## 下一步建议

1. 使用 `second_life_split/train/` 作为训练补充数据，对当前冠军模型、LSTM、Transformer 分别进行迁移校准。
2. 正式评价时同时使用两类 A 级验证集：UConn-ISU-ILCC RPT 验证集与本次 MathWorks Second-Life 验证集。
3. 单独报告“同源 Second-Life 验证结果”“Batch 2 Part 3 新组别验证结果”和“跨来源综合验证结果”，避免把数据来源差异掩盖掉。
4. 下一次明确训练时，建议先采用低学习率微调或冻结部分时序特征层，防止新增 Second-Life 数据把旧数据分布完全覆盖。
5. 在正式汇报中说明 SOH 是相对 second-life 起始容量定义；若后续找到原厂全新额定容量或首循环 BOL，再升级为全生命周期绝对 SOH。
