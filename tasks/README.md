# 学生科研任务

导师从 [ideas/](../ideas/README.md) 提供方向，再创建可执行、可验收的任务；学生将尝试和结果提交到对应任务目录。想法不等于结论，提交不等于验收。

## 任务列表

| 任务 | 类型 | 状态 | 负责人 |
|---|---|---|---|
| [T000 入门示例](T000-onboarding/brief.md) | 复现 | 未分配草案 | 待导师指定 |
| [T001 动态行为结构](T001-dynamic-behavior-structure/brief.md) | 开放研究 | 未分配草案 | 待导师指定 |
| [T002 单次推理自蒸馏](T002-one-step-distillation/brief.md) | 开放研究 | 未分配草案 | 待导师指定 |
| [T003 淘宝 Native LOOM 功能复现](T003-taobao-reproduction/brief.md) | 复现 | 未分配草案 | 待导师指定 |
| [T004 淘宝不同反馈结构的效果比较](T004-taobao-feedback-graphs/brief.md) | 开放研究 | 未分配草案 | 待导师指定 |

学生和 AI 先读[参与协议](../docs/STUDENT_AGENT_GUIDE.md)，再读对应目录的 `brief.md` 和 `task.json`。客户端未自动加载时，请显式指定这些文件和根目录 `AGENTS.md`。T003 拟从历史 Native 路径入手，T004 可从固定图起步。两项任务都要核查预测时点可知性。无法排除未来信息进入特征时标为 `blocked`，不得据此比较效果。

学生具体操作见 [参与指南](../CONTRIBUTING.md)。任务状态以各 task.json 为准；新增任务时更新本表。

## 工作流程

1. 导师复制 `templates/task.json` 和 `templates/brief.md` 到 `T001-short-name/`，填写问题、负责人、预算、验收标准和预期更新间隔。`T000-onboarding` 是未分配的入门示例。
2. 学生在开始运行前提交计划：数据与划分、对照、指标、seeds、预算及停止条件。开放任务也需要可检查的交付物。
3. 每次尝试创建 `submissions/YYYYMMDD-01/`，复制提交模板。提交报告、实际配置、复跑命令、逐 seed/逐任务指标和实验依据；失败或受阻也要记录。
4. 学生通过同一 LOOM 仓库的分支/PR 提交。PR 尚未合并时，导师可在 PR 内检查；只扫描默认分支会遗漏这些进展。
5. 学生将状态改为 `awaiting_review`。导师使用 [验收模板](templates/review.md) 在 `reviews/` 写验收意见，指向具体 submission 和代码 commit，再决定 `accepted` 或继续修改。学生不能自行代表导师验收。

结果直接放在 task 里；大型数据、权重和完整日志保留在实验存储中，记录可访问地址与内容校验值。不要提交密钥、个人数据或无法分享的原始数据。

## 任务类型与验收

- `quantitative`：预先约定数据/划分、基线、指标方向和门槛、共同 seeds、容量/算力预算；逐任务报告，不以单个最好 seed 验收。没有达到目标也必须保留真实结果。
- `open`：约定问题边界、应排除的解释、最小对照和交付物；验收研究过程与证据质量，不预设一定有提升。
- `reproduction`：约定需要复现的环境、命令、输出和允许误差；区分功能复现与效果复现。

指标门槛和更新周期由导师按任务填写；示例不自动授权 GPU 实验。任务变更通过 PR 留下原因，不在看到结果后悄悄降低标准。

## 状态

`draft` → `ready` → `in_progress` / `blocked` → `awaiting_review` → `accepted`；也可 `paused` 或 `closed`。`closed` 表示终止，不意味着实验成功。

## 进度检查

在仓库根目录运行（仅标准库，无需 PyTorch）：

```bash
python tools/check_research_progress.py
python tools/check_research_progress.py --json
python tools/check_research_progress.py --strict
```

扫描器验证记录格式并输出提醒；`--strict` 因格式错误、实验/分析缺少必填依据或本地证据文件不存在退出非零；不因结果为负或任务受阻退出非零。它不运行学生代码、不训练、不访问外部证据，也不自动验收。git 提交时间只证明有提交，submission 时间是作者自报；二者都不能证明实验确实执行。

定期扫描应额外读取 GitHub 的默认分支与开放 PR、PR 更新时间/检查状态，并比较上次扫描。断网或无权限应标记“未知”，不能报告“学生没有进展”。只因文档更新不能声称实验有进展；未更新也不能自动推断学生没工作。提醒指出缺失证据和下一步，不按 commit 数评价学生。

## 导师周期报告

- 本周期新增/变更的任务与 submissions（链接到 commit/PR）。
- 已提交的实验依据、无法访问的证据、尚未复现的结果。
- 与预先约定验收标准的差距、失败和负结果。
- 等待导师决策、超期未更新、资源/环境阻塞。
- 下一步建议；不得自动合并、验收、启动训练或向学生发消息。

仓库内的扫描器只检查当前 checkout；导师另行配置的每日扫描覆盖默认分支与开放 PR。这不是仓库自带的 GitHub Actions，学生无需配置个人定时任务。

提交字段说明：`stage` 使用 `plan`、`experiment`、`analysis` 或 `blocked`；`submitted_at` 填真实的带时区 ISO 时间（模板日期必须替换）。`report` 是相对 submission 目录的文件路径；`config` 填实际配置位置。实验/分析提交必须填写非空 code_commit、command、config 和 evidence；plan/blocked 可以没有实验依据。

`evidence` 是定位符字符串列表（不要在字符串内加入“相对本目录：”等解释）：

```json
["metrics.json", "logs/output.txt", "repo:configs/portable/default.yaml", "https://example.org/run-artifacts"]
```

- 普通路径相对 submission 目录；`repo:` 前缀相对仓库根目录。本地文件必须存在，不能使用绝对路径、逃逸仓库的路径或指向仓库外的符号链接。
- 远端引用支持带主机/桶名称的 http、https、ssh、s3、gs URL；仅核查格式，输出 `remote_unverified` 提醒，不联网也不认定远端可访问。
- 本地文件存在只标记 `local_exists`，不代表指标真实、校验值匹配或实验已独立复现。URL、配置文字、commit 真实性和内容仍需人工复核。
- 字段类型错误会输出可读错误并继续检查其余任务。
