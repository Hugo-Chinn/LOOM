# 20261218-02 数据指纹与预测时点可知性核查

## 结论

- 全量预处理成功（exit 0）。数据指纹与 HISTORICAL_REPRODUCTION.md 记录的 7 项全部一致：行数、日期、时区、标签顺序、user_id/item_id 词表、块数。
- **可知性核查不通过。** 现有预处理把历史曝光的 cart/fav/buy 位定义为"曝光后 86400 秒内是否发生"，而模型在预测时点看到的历史中，有一部分窗口尚未关闭。合成成对检查确认：只改动预测时点之后的一条 buy，目标样本 B 的模型输入、嵌入和预测都会变化。真实数据中这类历史位置约占 47%~66%。
- 来源：问题出在现有预处理构造（`research/data/Taobao/preprocess_Taobao_seq_action.py` 生成 `full_action_seq`，加上 dataloader 按 `seq_len` 截取历史）。我从手头文件无法核实这份脚本是否与 UniRank 上游完全一致，所以这里不归责到具体作者，待周一与导师确认。
- 按学生本人的要求，训练没有因为泄漏而暂停。20261218-03 的 4 seed 结果只能作为**已知泄漏下的功能复现**，不能作为效果结论。历史 AUC 用的是同一种预处理口径，因此也不能证明修复前后的差异。

## 1. 数据指纹（evidence/data_fingerprint.json）

| 项目 | 记录值 | 本次 | 一致 |
|---|---|---|---|
| Train / valid / test 行数 | 17822296 / 2871767 / 2907238 | 17822296 / 2871767 / 2907238 | 是 |
| Train 日期 | 2017-05-06 ~ 05-11 | 05-06 ~ 05-11（每天 2.89M~3.04M 行） | 是 |
| Valid / test 日期 | 05-12 / 05-13 | 05-12 / 05-13 | 是 |
| 时区 | Asia/Shanghai | Asia/Shanghai | 是 |
| 标签顺序 | is_click, cart, fav, buy | 同 | 是 |
| user_id / item_id 词表 | 470571 / 846812 | 470571 / 846812 | 是 |
| 块数 | 32 / 8 / 8 | data、user_info、item_info 均为 32 / 8 / 8，全部配对 | 是 |

样本日期取自每个样本自身的曝光时间，即 `full_timestamp_seq[seq_len]`。

标签正例率（is_click / cart / fav / buy）：

| Split | is_click | cart | fav | buy |
|---|---|---|---|---|
| train | 5.004% | 0.401% | 0.294% | 0.161% |
| valid | 4.718% | 0.363% | 0.269% | 0.141% |
| test | 4.772% | 0.306% | 0.228% | 0.090% |

文件清单：146 个 parquet/json 文件，逐个记录了 SHA-256，清单摘要为 `167d5502358fff8c96bb888f5015f19599680946d10bcb209537e1c864fe488b`。指纹一致并不能证明行内容和历史顺序与历史数据相同，HISTORICAL_REPRODUCTION.md 也明确说明了这一点。

## 2. 合成成对检查（evidence/synthetic_pair_report.json）

构造：用户 1001 先在 T0+100 秒点击了 A，再在 T0+120 秒曝光 B（A 在 B 的历史中）。两组数据只差一条 T0+150 秒、与 A 匹配的 buy 行为，这条 buy 晚于 B 的预测时点。两组走完全相同的真实预处理、dataloader 和 RankMixer DAGTrue 前向，使用同一份权重，在 CPU 上运行，关闭 compile 和 bf16。

| 层 | 结果 |
|---|---|
| A 自身标签 | 变化 [1,0,0,0] → [1,0,0,1]（干预生效） |
| B 标签 | 不变 |
| B 历史中 A 位置的 action id | 变化：`is_click`(9) → `is_click\|buy`(10) |
| loader 序列 mask | 不变 |
| loader buy 任务 mask（A 位置） | 变化 0 → 1 |
| 模型输入 action | 变化 |
| 模型输入 item_id / 注意力掩码 | 不变 |
| 历史序列嵌入 | 变化，max\|Δ\| 3.04e-4 |
| target attention 池化输出 | 变化，max\|Δ\| 1.30e-5 |
| B 的各任务预测 | 变化，max\|Δ\| 4.51e-5 |

结论：在 B 的预测时点还不存在的未来事件，改变了 B 的输入和预测。

## 3. 真实数据时点统计（evidence/real_data_knowability.json）

统计范围：每个样本实际送入模型的最近 ≤100 个历史位置。"窗口未关闭"指 `t_s - t_h < 86400`。原始数据只记录窗口内是否发生，不记录行为的具体时间，所以未关闭窗口中的正位只能算"可能违规"；未关闭窗口中的 0 位同样带有未来信息，即"截至目前未发生"和"窗口内不会发生"被混在了一起。

| Split | 历史位置 | 未关闭窗口位置（占比） | 含未关闭窗口的样本（占比） | 未关闭窗口中 cart/fav/buy 正位 | 跨划分边界的未关闭窗口位置 / 其中正位 |
|---|---|---|---|---|---|
| train | 782,035,482 | 513,630,459（65.7%） | 16,872,450（94.7%） | cart 1,933,027 / fav 1,569,246 / buy 744,287；任一为正 3,940,578 | 0 / 0 |
| valid | 175,370,218 | 85,062,652（48.5%） | 2,739,591（95.4%） | 282,527 / 243,962 / 113,775；任一 598,200 | 27,777,024 / 197,813 |
| test | 186,139,312 | 86,644,346（46.5%） | 2,772,505（95.4%） | 277,011 / 230,154 / 84,654；任一 562,874 | 26,798,135 / 194,191 |

补充说明：

- 同一时间戳的历史位置：train 47,027,308，valid 7,520,335，test 7,672,604。raw_sample 不提供点击时间，所以这些位置上的 click 位能否在预测时点获知无法判定。其中 click 正位分别为 1,972,264、295,336、304,659。
- 跨划分边界：valid 和 test 有一部分历史来自前一个划分，窗口跨过了划分起点。也就是说，训练期曝光的 cart/fav/buy 位编码了 valid/test 当天的行为。

## 4. 影响范围

- 影响所有使用 `use_behavior_embedding` 或 action 序列的 Taobao_Action 实验，包括本任务的 4 seed，以及按同一口径产生的历史 AUC。
- 指标对比（本次 vs 历史、模型 vs 模型）只能在同一泄漏口径下进行，不代表在线可得信息下的效果。

## 5. 可能的修复（待导师决定，未实施）

1. 历史位置的 cart/fav/buy 位只在 `t_s - t_h >= 86400` 时保留，否则置为"未知"。这样不需要额外数据，但需要修改预处理或 dataloader。
2. 保留行为的首次发生时间（`retain_transition_timestamps`），只计入发生时间 < t_s 的行为。这样更准确，但需要重新预处理。
3. 历史只保留 click 位，作为下界对照。

任何一种修复都会改变数据口径，历史 AUC 也就不再可比，需要重新定义验收。

## 复现命令

```bash
python -I tasks/T003-taobao-reproduction/scripts/data_fingerprint.py <DATA_ROOT>/Taobao_Action <OUT>/data_fingerprint.json
python -I tasks/T003-taobao-reproduction/scripts/real_data_knowability.py <DATA_ROOT>/Taobao_Action <OUT>/real_data_knowability.json 100
python -I tasks/T003-taobao-reproduction/scripts/synthetic_pair_check.py <REPO> <OUT>
```
