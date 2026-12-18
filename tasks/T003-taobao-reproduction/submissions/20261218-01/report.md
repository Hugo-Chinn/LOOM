# 20261218-01 · 计划

## 计划/实际执行

- **问题**：在淘宝真实数据上走通历史 Native RankMixer width-2 `DAGTrue`（训练 → 验证选模 → 重载最优权重 → 最终 Test），并先核查预测输入是否混入预测时点之后才可知的信息。属于**功能复现**；不做效果复现，历史 AUC 仅作参考，不作门槛。
- **实现版本**：本地 git 仓库（快照导入 commit `66e3f5e`，分支 `student/zehaoguo/T003-taobao-reproduction`）。快照未关联上游 commit，推送前需对照 `Hugo-Chinn/LOOM` 确认来源版本。
- **数据**：Ali_Display_Ad_Click 四个 CSV（tar.gz）。按 `docs/HISTORICAL_REPRODUCTION.md` 完整参数预处理到 `$RESULTS/preprocessed/Taobao_Action`（`$RESULTS` = 受控云端存储 `remote_results/T003`，本地盘仅余约 124 GB）。
- **环境**：`.venv`，Python 3.10.12，PyTorch 2.14.1+cu130，驱动 580.178.04（CUDA 13.0），`pip check` 无冲突；历史单测 76 passed / 6 skipped（skip 为默认跳过的 legacy acceptance）。pytest 装在临时目录，未写入 `.venv`。
- **设备**：8 × A100-SXM4-80GB（与他人共享）；本人启动的并发进程不超过 4 个。

## 预算（学生本人已批准，导师未确认）

| 项 | 内容 |
|---|---|
| 预处理 | 指南参数完整 1 次；单次 8 h 超时 |
| 可知性核查 | 合成 CPU/GPU 成对检查 + 真实数据逐 split 时点统计；不训练 |
| 小样本试跑 | seed 20262027，每 split 1 个 block，≤ 2 次，各 ≤ 1 h；仅证明流程 |
| 完整功能复现 | seeds 20262027–20262030 各 1 次；总计 ≤ 5 次（含 1 次失败重跑）；每次 ≤ 6 h |
| 并发 | 先串行验证 1 个 seed，再其余并行；每 run 独立可写数据副本 |
| 停止条件 | 词表/指纹不符、可知性核查未通过、NaN/Inf、OOM、超时、缺 Load best model 或最终 Test 环节 |

## 结果

尚无。本记录不含任何指标。

## 验收对应关系

| 验收项 | 计划交付 | 状态 |
|---|---|---|
| 1 数据来源/划分/标签/词表/分块 | 预处理日志、split 行数/日期/标签分布、meta 核对、文件清单哈希 | 未测 |
| 2 预测时点可知性 | 合成干预逐层对照表 + 真实数据时点统计；不通过即 `blocked` | 未测 |
| 3 训练/选模/重载/Test | 仅在 2 通过后进行；日志片段与产物 SHA-256 | 未测 |
| 4 可复跑配置、环境、命令、逐 seed 四任务核对表 | 脱敏 YAML、provenance、命令、核对表 | 未测 |

## 分析与下一步

先读代码得到的风险判断（待核查证实）：`full_action_seq` 中每次曝光的 action 编码了 click 与曝光后 86400 s 内的 cart/fav/buy；加载器按 `seq_len` 截取该用户此前曝光的 action 作为历史输入。若较早曝光 A 的窗口内反馈发生在后一曝光 B 的时间之后，B 的输入就包含 B 时点尚不可知的信息。下一步用合成干预和真实数据统计确认或排除。
