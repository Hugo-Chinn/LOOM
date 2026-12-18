# T003 · 淘宝 Native LOOM 功能复现

**未分配草案。** 先读[任务记录](task.json)与[学生 AI 协议](../../docs/STUDENT_AGENT_GUIDE.md)。仅用淘宝真实数据做功能复现。拟从历史 Native RankMixer 的 width-2 DAGTrue 入手，完整效果基线尚未验证。T000 的合成样例、portable CLI 和 Head-LoopMT 均不能替代本任务。

## 运行前

1. 先查同任务 submissions、PR 与导师意见。确认负责人和导师，提交 plan，约定数据版本与授权路径、是否允许小样本、设备、环境、seed、最大 runs/epochs、时限和停止条件。分配并批准后才运行。暂按模板每 7 天更新，周期待确认。缺数据、权限或依赖冲突时提交 blocked 和脱敏错误摘要。
2. 按[历史复现指南](../../docs/HISTORICAL_REPRODUCTION.md)核对独立环境、PyTorch/CUDA、[研究依赖](../../research/requirements.txt)和 `python -m pip check`。记录运行 commit、软件版本和实际设备。下列命令从仓库根目录执行，变量须替换为已确认的本地值。
3. 使用获准的 Ali_Display_Ad_Click，不能换成 UserBehavior.csv。有合规预处理副本时先核验。否则按指南完整参数运行 [预处理脚本](../../research/data/Taobao/preprocess_Taobao_seq_action.py)，输入 raw_sample、ad_feature、user_profile、behavior_log 四个 CSV，输出到 `$DATA_ROOT/Taobao_Action`。核查曝光点击及曝光后 86400 秒内按类目/品牌匹配的行为标签，后者不能解释为精确广告转化。
4. 记录各 split 日期、行数、标签分布、块数及文件清单摘要哈希，对照指南。检查 meta_data.json 的标签顺序 is_click/cart/fav/buy、词表及 train/valid/test 各自的 data、user_info、item_info Parquet。校验通过仍需核对样本与划分。缩样方案和兼容性待确认，词表不符时停止，不绕过校验。

## 训练前核查预测时点可知性

此前历史 RankMixer 路径的合成 CPU 检查观察到，改变 B 曝光之后才发生的 A 购买事件，会改变 B 的历史 action。该观察仅涉及这条合成输入路径，不能外推至 Portable LOOM 全链或量化真实数据上的影响。先按风险未排除处理。

1. **追踪输入。** 明确预测时点、同时间戳的处理和事件实际可用时间。预处理把前向窗口标签编码为 action 并写入 full_action_seq。[加载器](../../research/unirank/pytorch/dataloaders/unirank_dataloader.py)按 seq_len 截取历史并生成 action 与掩码。[数据配置](../../configs/research/config_rankmixer_structure_ablation_dag/dataset_config.yaml)启用 action，[RankMixer.forward](../../research/model_zoo/RankMixer.py)将 item_dict 嵌入后取历史部分做注意力。曝光已发生不保证其窗口内反馈当时已知。未来事件可作监督标签，不能提前进入预测输入。
2. **做成对检查。** 用合成样例单独诊断，固定同一用户的曝光 A（100 秒）、B（120 秒）及 B 时点前的全部事件。只增删 150 秒发生、匹配 A 且不匹配 B 的购买。确认 A 的 buy 标签随之变化以验证干预有效。固定词表、模型权重与推理模式，逐层对照 B 的历史 action、加载器掩码、模型实际输入、序列嵌入和注意力掩码。B 的预测输入必须不变。区分加载器生成的任务掩码与模型实际使用的掩码。
3. **核对实际数据。** 对每个 split 检查历史反馈及其他特征的来源时间、可用时间与预测截止时间，覆盖窗口重叠、同时间戳和跨划分边界。记录代码版本、配置、检查命令、脱敏样例差异、检查范围、违规数与无法判定数。仅有曝光时间或合成检查通过均不足以证明真实输入合规。
4. **决定能否继续。** 发现泄漏、缺少必要时间证据或仍无法排除未来信息进入特征时，提交 `stage=blocked`，说明影响范围及解除条件，暂停后续训练和效果比较。已有输出仅留作诊断。若修订特征或预处理，记录版本差异、重建受影响数据并复核，另列与历史口径的差异。

## 可知性核查通过后串行走通与验收

用独立可写数据副本，初始化可能改写元数据。DATA_ROOT 为父目录，CFG 和 OUT 为每次新建的绝对路径，CFG 运行前须不存在。SEED 从历史 20262027 至 20262030 中按计划选取，GPU 为授权的单卡编号。先验证一个获批的 run，原预设可能遍历全量数据，命令本身不限制样本量。

```bash
python research/prepare_native_config.py --dataset taobao \
  --data-root "$DATA_ROOT" --output "$CFG" --model-root "$OUT"
CUDA_VISIBLE_DEVICES="$GPU" python research/run_expid.py \
  --config "$CFG" --expid "DAGTrue_S${SEED}" --gpu "$GPU"
```

- [配置工具](../../research/prepare_native_config.py)应生成 dataset_config.yaml、model_config.yaml 和 provenance.json。核对数据路径、输出根目录与实际 expid。生成四个配置不代表获准运行四次。
- 在 `$OUT/Taobao_Action/` 核查日志与 checkpoint。保留训练结束、验证选模、Load best model 与最终 Test evaluation 的日志片段，核对退出状态、权重文件和重载路径。缺环节时记录阻塞，不宣称跑通。
- 交付核对表，每行一个 seed × 任务，列出数据规模、验证指标、最终 Test AUC/logloss、对应日志位置与状态。逐项检查有限值，缺失或单类导致指标无定义时标明原因，不填零。验证集用于选模，测试结果仅作最终记录。
- 小试只证明该规模的流程。若另获效果复现授权，先确认历史数据一致性、完整种子计划、主指标与允许误差，再逐 seed、逐任务列出指南历史 Test AUC、实测值及实测减历史的差值。条件不符标为不可比，不能据此宣称复现历史效果。

## GitHub 交付

按[参与指南](../../CONTRIBUTING.md)在本任务 `submissions/YYYYMMDD-01/` 复制 [submission.json](../templates/submission.json) 和 [report.md](../templates/report.md)，每次尝试递增编号。填真实作者、带时区时间、阶段和下一步。实验或分析必填 code_commit、command、config、evidence。附脱敏的实际 YAML、来源记录、完整复跑命令与环境、逐任务原始指标、核对表和日志摘录。运行时有改动则附可分享补丁及哈希。

将时点核查报告和脱敏差异表列入 evidence，受阻时也保留已有证据。证据填提交目录相对路径、`repo:` 仓库路径或完整 URL。完整日志和权重放在受控存储，附 SHA-256，确认导师可读取，无法验证时明确标记。公开仓库不得上传原始数据、凭据、私有路径或个人信息，配置中的路径改为占位符并说明映射。

运行 `python tools/check_research_progress.py --strict`，按参与指南检查差异与测试。获发布授权后从同仓库 `student/<用户名>/T003-taobao-reproduction` 分支向 main 提交或更新[模板 PR](../../.github/PULL_REQUEST_TEMPLATE.md)，链接记录并逐条回应验收项。未完用 Draft，待审改 awaiting_review，只有导师在 reviews/ 验收。
