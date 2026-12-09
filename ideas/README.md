# LOOM Ideas 与尝试记录

集中记录基于 LOOM 的研究想法、实验计划、成功或失败的尝试，以及证据支持的结论。

## 目录与命名

- 每个 idea 一个目录：`I001-short-name/`，其中 `idea.md` 保存假设和当前判断。
- 每次尝试独立记录：`I001-short-name/attempts/YYYYMMDD-01.md`，保留失败、负结果和未完成的尝试。
- 无特定 idea 的基础验证：放在本目录的 `attempts/`。
- 模板：[idea](templates/idea.md)、[idea review](templates/review.md)、[尝试记录](templates/attempt.md)。
- Idea review 放在对应 idea 的 `reviews/YYYYMMDD-review.md`，是研究建议，不等于 task 内导师的验收。

提出新 idea 时复制模板、分配递增 ID，并更新下方索引。实验开始前写预算和停止条件；结束后补充结果、证据位置和下一步。创建记录本身不意味着授权运行实验。

## 与学生任务关联

导师可将方向拆成 [tasks/](../tasks/README.md) 中的任务。任务内保存学生 submissions 和导师 reviews；idea 记录链接到这些任务，不重复维护两份结果。

## Idea 索引

| ID | 想法 | 状态 | 最新尝试 | 当前结论 |
|---|---|---|---|---|
| I001 | [动态行为结构](I001-dynamic-behavior-structure/idea.md) | 待验证 | 尚无登记的新实验 | 固定结构差异与集成收益为负责人报告的观察；动态单模型待验证。[意见](I001-dynamic-behavior-structure/reviews/20261209-owner-notes.md) |
| I002 | [单次推理自蒸馏](I002-one-step-distillation/idea.md) | 待验证 | 尚无登记的新实验 | 探索多轮训练、单次部署；质量与效率尚待验证。[意见](I002-one-step-distillation/reviews/20261209-owner-notes.md) |

状态可使用：待讨论、待验证、进行中、已有初步证据、暂缓、否定。

## 基础验证

| 日期 | 记录 | 结论范围 |
|---|---|---|
| 2026-12-08 | [Beta 功能测试与修复](attempts/20261208-beta-smoke.md) | 核心执行与工具链功能，不代表方法优越性 |

## 记录约定

- 明确采用 portable LOOM、历史 Native LOOM，还是 Head-LoopMT；它们不能混为同一实现。
- 区分假设、预期、实际观测和解释；未测项写“未测”，不要填推测数值。
- 记录代码 commit 及未提交补丁、配置、数据版本/划分、seed、环境、命令和输出位置。
- 每个任务分别记录指标；比较时固定骨干、数据、优化器和训练预算，并说明参数量变化。
- 调参和选择使用验证集；测试集只用于最终评估。保留失败与缺失的 runs。
- 日志、权重和数据保留在实验存储中，这里只保存小型配置、汇总和可定位的证据链接。
- 合成数据 smoke test 只证明功能；单 seed 或共享 GPU 上的耗时不能支持稳定收益或效率结论。
- 新架构实现同时遵循 [架构实验模板](../docs/AGENT_TASK_TEMPLATE.md) 和 [AGENTS.md](../AGENTS.md)。
