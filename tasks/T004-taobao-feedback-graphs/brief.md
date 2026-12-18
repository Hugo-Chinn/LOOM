# T004 · 淘宝不同反馈结构的效果比较

**开放研究草案，尚未分配。** 先读[任务记录](task.json)、[学生 AI 协议](../../docs/STUDENT_AGENT_GUIDE.md)和 [I001](../../ideas/I001-dynamic-behavior-structure/idea.md)。在相同淘宝样本上，不同反馈结构对各任务的预测效果有何影响？先定义每种结构如何组织反馈、传递信息和产生预测，再确定比较范围。已有固定图可作为第一组实验，结论只覆盖实测结构。

[T001](../T001-dynamic-behavior-structure/brief.md) 研究动态单模型及集成对照。若候选涉及动态拓扑，先核对并复用其方案和证据，避免重复。RankMixer 的动态父节点融合可在既定父节点间调权，不能据此认定已支持动态换图。对未找到可用入口的变体，标为待实现或待核实，列出所需配置、实现、测试与预算，另行确认后再纳入。

## 前置条件与计划

1. 查已有 submissions、PR 和导师反馈，链接 [T003](../T003-taobao-reproduction/brief.md) 的跑通记录或等价证据。逐项核对数据指纹、代码、配置、seed 和评估协议。仅在完全匹配且原始证据可查时复用基线。历史表或缩样小试不能替代正式对照。
2. 先提交 plan，写出假设、可能的逐任务回退及判读规则。指定参考结构和至少一个不同的候选结构。结构集合、实现路径、评估 split、指标及方向、主次关系、聚合与配对方法、允许回退与判定门槛、数据版本和授权路径、共同 seeds、设备、最大 runs/epochs、时限与停止条件均待导师确认。列清结构 × seed 矩阵及小试开销，分配和批准后再跑。暂按模板每 7 天更新，周期待确认，受阻提交 blocked。

## 比较前核查预测时点可知性

按 [T003 的可知性检查](../T003-taobao-reproduction/brief.md)逐一核验参考和候选。历史 RankMixer 合成 CPU 检查曾观察到 B 之后的 A 购买会改变 B 的历史 action，不能据此判断 Portable LOOM 全链。相同输入管线也可能让所有组共享同一泄漏。

- 对照预测截止时间与各特征可用时间，核查各 split 和边界。可复用版本、指纹与处理逻辑一致的数据检查记录。对每条实际输入路径重复未来事件增删检查，确认干预改变 A 标签但不改变 B 的输入、历史嵌入或实际使用的掩码。若结构选择或路由依赖样本，也检查其输入和决策，固定随机性。
- 提交逐结构核查表，列明代码与数据版本、命令、截止规则、检查覆盖、字段差异、违规及未知数、证据链接。任一组无法排除未来信息进入特征时提交 `stage=blocked`，暂停比较，已有指标仅作诊断，不作可信效果证据。修正后统一数据口径，复核所有受影响组并重新取得可比结果。

## 如何构造可比实验

每组对照只改变事先定义的结构因素，提交结构描述、配置差异及实际执行证据。其他变体沿用下列控制条件，结构必需的额外变化单独列出，无法隔离时限制归因。

### 固定图起点（可选）

- **只主动改变 behavior_graph。** [历史 YAML](../../configs/research/config_rankmixer_structure_ablation_dag/model_config.yaml) 中每个节点列出其父节点。DAGTrue 为 is_click → {cart, fav} → buy。可讨论的 DAGCartRoot 为 cart → {is_click, fav} → buy。逐图提交完整映射，核查节点恰为四个标签，无环、无自环、父节点合法。DAGEmbedShuffle 涉及嵌入置换，不能充当不同拓扑。
- **保持一致。** 使用 Native RankMixer width-2、同一 Taobao_Action 数据快照与 train/valid/test、标签顺序和窗口、特征与采样、初始化策略、共同 seeds、骨干、循环次数、参数共享、融合规则、读出、损失及辅助权重、优化器与学习率、batch、训练上限、早停、验证选模、精度和设备。按 seed 比对解析后的配置，除图、实验名和输出位置外的偏差均须解释，无法匹配时单列。
- **检查图带来的连带变化。** [RankMixer](../../research/model_zoo/RankMixer.py) 的 deep_progressive 按图的后代节点施加辅助监督。列出各任务实际监督节点、融合位置、参数量、训练步数与耗时。覆盖或成本变化时只解释该配置下的整体图差异，不能单独归因于传播路径。

## 固定图运行步骤（仅在核查通过并获批后）

1. 按 T003 核对环境和数据，串行使用独立可写副本。每个 run 用新 CFG 和 OUT。先按 T003 的 prepare_native_config 命令生成本地配置，保留重定位后的 dataset_config.yaml 及 Base。该工具仅生成 DAGTrue，无法直接选择其他图。
2. 在本地副本中用 YAML 解析器读入完整历史 YAML，展开锚点。深拷贝同 seed 的 DAGTrue 条目到新 expid，仅用获批候选条目的 behavior_graph 替换对应字段，保存到 CFG 下的 model_config.yaml。记录来源、改动与实际映射，不改历史文件。例如选用上述候选时可命名为 `DAGCartRoot_S${SEED}`，先与原预设核对差异。基线直接使用 `DAGTrue_S${SEED}`。
3. 从仓库根目录执行下列单次命令，EXPID 必须是本次配置中的完整键，GPU 为获批单卡编号。先小试核查各图实际加载、四任务输出及 checkpoint 重载，再按冻结矩阵执行。入口默认有 test_data 时会评测测试集，小试结果隔离，禁止据此选图或调参。

```bash
CUDA_VISIBLE_DEVICES="$GPU" python research/run_expid.py \
  --config "$CFG" --expid "$EXPID" --gpu "$GPU"
```

## 验收与 GitHub 交付

- 每个计划 run 留一条状态记录，逐任务原始表包含结构、seed、split、is_click/cart/fav/buy 中的任务名、指标名与值、选中轮次及证据位置。保留全部实际输出。历史 YAML 配置了 AUC 和 logloss，最终效果口径按事先确认的计划执行。只用验证集选模，报告历史入口的测试结果时只取最终 Test evaluation。失败、缺失、无定义均注明原因，禁止填零或只报最优 seed。
- 比较表按候选结构 × 任务 × 指标列出共同有效 seeds、配对数、参考值与候选值、逐 seed 差值及波动。差值方向及汇总方法依计划注明。两侧使用同一配对子集，列出排除项。无配对则未测，仅一对则波动未知。区分小试、单次观察和跨 seed 证据，逐任务说明收益、回退与局限，负结果也可验收。
- 按[参与指南](../../CONTRIBUTING.md)在本任务 `submissions/YYYYMMDD-01/` 每次新建独立编号，填写 [submission.json](../templates/submission.json) 和 [report.md](../templates/report.md)。实验或分析填真实 code_commit、command、config、evidence。附时点核查表、各结构脱敏实际配置与 diff、复跑命令、环境、数据指纹、原始指标、比较表、日志摘录和失败清单。有未提交代码时附可分享补丁与哈希。
- evidence 使用提交目录相对路径、`repo:` 仓库路径或完整 URL。完整日志与权重放受控存储，附 SHA-256 并核实导师可读，未核实则标明。公开材料用占位符说明路径映射，排除原始数据、私有信息和凭据。
- 运行 `python tools/check_research_progress.py --strict` 并按参与指南检查差异与测试。获发布授权后从同仓库 `student/<用户名>/T004-taobao-feedback-graphs` 分支向 main 创建或更新[模板 PR](../../.github/PULL_REQUEST_TEMPLATE.md)，链接计划与结果，逐条回应标准。未完用 Draft，待审改 awaiting_review，导师在 reviews/ 验收。
