# 20261219-01 · 时点可知性核查、泄漏修复与冻结计划（stage=plan）

## 计划/实际执行

**问题。** 在同一淘宝样本上，只改变 RankMixer（Native width-2，`loop_topology: dag`，`supervision_mode: deep_progressive`）的 `behavior_graph`，各任务的 Test 效果有何差异？比较前须先排除未来信息进入特征。

**环境。** Python 3.10.12，torch 2.14.1+cu130，8× A100-80GB（与他人共享，单卡运行，同时最多 4 个本人 GPU 进程）。本地目录不是 git 仓库，代码版本以“基线文件 SHA-256 + 补丁”记录（`evidence/SHA256SUMS`）。

### 1. 发现：历史管线存在未来信息泄漏

- **机制。** 预处理把 cart/fav/buy 按 user+cate_id+brand 在曝光后 86400s 窗口内匹配，编码为 action code（16 种，例如 `is_click|buy`=10），并写入用户历史 `full_action_seq`。dataloader 把历史 action 作为特征（`action active: true`），同时据此构造 task multi_masks。对目标曝光 B（时间 t），历史曝光 A（时间 < t）的窗口在 t 时可能尚未关闭。A 在 t 之后才发生的购买仍会写进 B 的历史输入。
- **合成干预（`evidence/ab_intervention.json`）。** A 在 T0+100（点击），B 在 T0+120，C 在 T0+300。只增删一条 T0+150、与 A 同 cate/brand 的购买。干预把 A 的 buy 标签从 1 翻为 0。在原管线（full）下，B 的历史 action id 由 `[9,6,6,9,0]` 变为 `[9,6,6,10,0]`；multi_masks、送入注意力的序列嵌入、注意力池化输出和四任务预测（最大差 2.55e-4）都随之改变。
- **真实数据（T003 同版本数据，test block 0，60k 样本，`evidence/audit_T003_data_full_test0.json`）。** 当历史中存在“同 cate/brand、窗口未关闭、带该标签反馈”的曝光时，目标正例率为：cart 41.9%（基线 0.307%），fav 50.0%（基线 0.240%），buy 100%（基线 0.108%）。被标记的样本覆盖 cart/fav/buy 正例的 28.3%/31.9%/27.7%。旧数据未保存事件时间，12,227 个可见反馈位置的可知性无法判定。
- **结论。** 所有结构共享同一输入管线，因此共享同一泄漏。T003 的 4 个 seed 结果（`remote_results/T003/runs/full_S2026202{7..30}`）只作诊断，不作 T004 参考。

### 2. 修复 B（导师已批准）

补丁 `evidence/t004_causal_visibility.patch`（203 行），涉及 2 个文件：

- `research/data/Taobao/preprocess_Taobao_seq_action.py`：开启 `--retain_transition_timestamps` 时，user_info 额外写入 `full_first_{cart,fav,buy}_time_seq`（与 `full_timestamp_seq` 对齐，无事件为 -1）。不开启该参数时输出与原版相同。
- `research/unirank/pytorch/dataloaders/unirank_dataloader.py`：新增 `history_feedback_visibility`，取值 `full`（默认，行为与原版一致）或 `causal`。
- **截止规则（causal）。** 设目标曝光时间为 t。
  - 历史曝光时间 ≥ t 的位置保留物品，去掉全部反馈。
  - 时间 < t 的 is_click 保留。raw_sample 不记录点击时间，此处假定点击发生在下一次曝光之前。这一假定记为未核实项。
  - cart/fav/buy 只在首个匹配事件时间已知且严格早于 t 时保留。
  - 若某标签位已置位但没有事件时间，直接报错。缺少事件时间列的旧数据会被拒绝。
  - 改写在构造 mask/multi_masks 之前进行，因此特征与任务掩码同时是因果的。

### 3. 修复后的核查

| 检查 | 范围 | 结果 | 证据 |
|---|---|---|---|
| full 模式与原 loader 逐张量比较 | test block 3，4096 行，旧数据与新数据各一次 | batch_dict/item_dict/mask/multi_masks 全部相同 | `evidence/full_equiv_{T003,T004}_test3.json` |
| 合成 A/B，causal | B 的 action/mask/multi_masks/序列嵌入/注意力掩码/池化/预测 | 全部相同，预测差 0.0；C（购买之后）仍可见购买 | `evidence/ab_intervention.json` |
| 新预处理与 T003 的数据指纹比较 | 3 个 split × 3 种文件 × 全部 block，共 144 个文件 | 共享列逐列相同；行数 17,822,296 / 2,871,767 / 2,907,238；block 32/8/8；事件时间列与时间戳对齐，无早于曝光的事件 | `evidence/preprocess_compare_T003.json` |
| 经真实 collator 的端到端审计（max_len=100） | 全部 48 个 block，每 block 2000 行，共 96,000 行、4,807,992 个历史位置；其中同时刻位置 253,214 个，t 之后的位置 0 个 | causal 违规 0；与独立参考实现的不一致 0；非 action 张量与 full 模式一致。full 模式下不可知但可见的反馈：is_click 10,319 / cart 4,441 / fav 3,407 / buy 2,200 | `evidence/audit_collator_causal_realdata.json` |
| 样本级审计，新数据，test block 0，60k | full / causal | full 模式下可见的未来反馈：cart 2,717 / fav 1,766 / buy 818；causal 模式为 0 / 0 / 0。causal 下 buy 标记份额为 0 | `evidence/audit_T004_data_{full,causal}_test0.json` |
| 预处理单元测试 | `research/tests/test_taobao_transition_labels.py` | 5/5 通过（venv 无 pytest，使用手动 runner） | — |

**逐结构核查表。** 7 个结构使用同一数据快照、同一 collator（causal）和同一特征。图只作为模型内部的固定父节点映射，不依赖样本，也不改变输入。因此上表的输入核查对每个结构都成立。差别只在图本身（见第 4 节）。所有结构不存在样本相关的路由或随机结构选择。

| 结构 | 代码版本 | 数据版本 | 截止规则 | 违规 | 未知数 |
|---|---|---|---|---|---|
| DAGTrue / DAGCartRoot / DAGFavRoot / DAGSinkSwap / DAGChainTrue / DAGChainReverse / DAGChainShuffle | 基线 + 补丁（SHA256SUMS） | T004 causal 预处理（与 T003 共享列相同） | causal（上述规则） | 0 | is_click 时间假定（raw_sample 无点击时间） |

### 4. 冻结的计划（导师已批准）

- **参考结构**：DAGTrue {is_click: [], cart: [is_click], fav: [is_click], buy: [cart, fav]}。
- **主候选**：DAGCartRoot {cart: [], is_click: [cart], fav: [cart], buy: [is_click, fav]}。
- **次候选**：DAGFavRoot、DAGSinkSwap、DAGChainTrue、DAGChainReverse、DAGChainShuffle，完整映射见 `evidence/build_run_config.py` 生成的 provenance。DAGEmbedShuffle 的图与 DAGTrue 相同，只做嵌入置换，按 brief 排除。
- **配置**：深拷贝同 seed 的 `DAGTrue_S{seed}`，只替换 `behavior_graph`，另加 `history_feedback_visibility: causal`、`keep_checkpoint: true` 和 run 本地路径。脚本校验：节点恰为四个标签、父节点合法、无自环、无环；与原预设逐键比较，除图之外无差异。
- **Seeds**：20262027–20262030，所有结构共用。
- **预算**：1 epoch，early_stop_patience 2（沿用历史 YAML），每个 run 时限 1h；28 个正式 run 加 7 个小试（每个 1 block）；同时最多 4 个单卡 run。失败重试 1 次，再失败记为失败。若泄漏复核失败，任务回到 blocked。
- **指标**：主指标为逐任务最终 Test AUC（越高越好），次指标为 Test logloss（越低越好）。选模用验证集 AUC（YAML monitor）。宏平均不作主结论。
- **判读规则**：逐 seed 计算候选 − 参考的配对差，报告均值、样本 std 和范围。只有当 4 个差值同号，且 |均值| > 参考结构的跨 seed std 时，才判为“收益”或“回退”；否则为“无可区分差异”。4 个 seed 不做显著性声明。
- **可能的逐任务回退**：DAGCartRoot 让 is_click 依赖 cart，可能削弱 is_click 主任务；ChainReverse 让 is_click 位于最深层，深监督覆盖与 DAGTrue 不同。

## 结果

本次为计划与核查记录，没有效果指标。小试结果隔离，不用于选图或调参。

## 验收对应关系

1. 参考、候选、实现状态、口径、seeds 和预算：**满足**（第 4 节）。
2. 时点可知性：**满足**。干预证据和真实数据证据见第 1、3 节。修复前的状态等同 blocked，已按批准方案修复并复核。
3. 同一数据与协议、监督覆盖、参数和成本：**部分满足**。数据一致性已核实，监督覆盖与成本见 20261219-02。
4. 原始指标、配对差值和失败清单：**未测**，见 20261219-02。

## 分析与下一步

- 修复改变了输入口径，结果不能与 T003 或历史 AUC 表直接对比。
- is_click 的可见性基于时间假定，未核实。
- 以上结果均为本人报告，尚未由他人复现。
- 下一步：小试，然后正式矩阵，然后分析（20261219-02）。
