# 学生参与指南

先接受仓库邀请，再从 [任务列表](tasks/README.md) 找到分配给自己的任务；研究方向见 [ideas](ideas/README.md)。不要直接推送 `main`，不要自行将任务标为导师已验收。

## 使用 Coding Agent 开始工作

仓库根目录的 [AGENTS.md](AGENTS.md) 要求 agent 主动执行
[学生参与协议](docs/STUDENT_AGENT_GUIDE.md)。另提供 CLAUDE.md 入口指向同一份规则。
工具是否自动加载这些文件取决于客户端及其设置；克隆仓库本身不会启动 agent 或运行实验。
如果 agent 没有主动识别流程，把下面这段发给它（替换用户名和任务）：

> 请先阅读并遵循 AGENTS.md、docs/STUDENT_AGENT_GUIDE.md 和 CONTRIBUTING.md。
> 我是 GitHub 用户 xxx，任务是 Txxx。请检查当前分支、任务要求和已有提交，
> 告诉我当前阶段与缺失信息，然后主动带我完成 idea review、实验计划、结果整理
> 和 PR 提交准备。不要捏造结果，不要替导师验收。

不知道任务 ID 时直接说明，agent 会帮助匹配或准备待讨论提案。首次使用时请让
agent 简短说明它读到的参与流程，便于确认指南已生效。

## 1. 获取代码并创建分支

```bash
git clone git@github.com:Hugo-Chinn/LOOM.git
cd LOOM
git switch main
git pull --ff-only
git switch -c student/你的用户名/T001-short-name
```

已有本地修改时先保存自己的工作，再切换分支。分支名和任务 ID 均替换为实际值。没有分配任务时，先联系导师；[T000 入门示例](tasks/T000-onboarding/brief.md) 可用于讨论计划，不代表已经分配给所有人。

## 2. 确认任务与运行计划

阅读任务的 `brief.md` 和 `task.json`，确认负责人、导师、数据/划分、对照、预算、验收条件和更新周期。提交计划后再按确认的预算运行。

安装和运行方法见 [README](README.md)。入门使用 portable CPU 合成数据；历史 Native LOOM 的数据与依赖见 [research 指南](research/README.md)，不能将两者当作同一 benchmark。开放任务不要求每次都提升，但必须有可检查的假设、对照、分析与结论边界。

## 3. 每次尝试提交一个目录

在仓库根目录执行，替换示例 ID 和日期：

```bash
mkdir -p tasks/T001-short-name/submissions/20261209-01
cp tasks/templates/submission.json tasks/T001-short-name/submissions/20261209-01/
cp tasks/templates/report.md tasks/T001-short-name/submissions/20261209-01/
```

填写 `submission.json` 的真实作者、带时区时间、阶段、报告路径和下一步；`id` 与目录名一致。阶段使用 `plan`、`experiment`、`analysis` 或 `blocked`。

实际实验同时提交：

- 运行代码的 commit；若运行时有未提交修改，附补丁及其校验值。结果提交的 commit 可以晚于运行代码 commit。
- 实际配置和完整复跑命令，包含数据版本、split、seed、设备与环境。
- 每个 seed、每个任务的原始指标及必要日志摘录，不只写最好的一次结果。
- 完整日志/权重的可访问位置与校验值；大型文件不放入 Git。
- 报告中的失败、负结果、缺失 runs、阻塞及下一步。未测项明确写“未测”。

`report` 相对 submission 目录；`config` 填实际配置位置。`evidence` 中普通路径相对 submission 目录，仓库根目录路径使用 `repo:` 前缀，也可填导师可访问的完整 URL。不要把路径说明文字混入定位符。
本地证据必须存在于仓库内；绝对路径、仓库外符号链接会被拒绝。远端 URL 只检查格式，会明确提醒未验证访问或内容。计划/阻塞记录可以没有实验指标，不得填造结果。

## 4. 检查并提交 PR

```bash
python tools/check_research_progress.py --strict
python -m unittest discover -s tools
# 模型代码发生变更时，还须运行对应测试，例如 python -m pytest tests -q
git add tasks/T001-short-name
# 实现文件、配置等按实际修改逐个 git add；提交前检查，避免带入数据和凭据。
git diff --cached
git commit -m "Record T001 experiment and findings"
git push -u origin HEAD
```

在 GitHub 创建 PR，base 选择 `main`，填写仓库提供的 PR 模板。工作尚未完成时使用 Draft PR，可持续更新同一个 PR，让导师看到过程。

准备验收时将任务状态改为 `awaiting_review`，在 PR 中逐条回应验收标准。导师在任务的 `reviews/` 留下决定并更新状态。PR 合并只意味着记录进入仓库，不自动代表方法提升或任务已验收。

## 5. 后续更新

按任务约定的 `update_every_days` 更新；遇到环境/数据/资源阻塞也提交简短说明。保留既有尝试，新实验用新目录。纠错需明确指出旧结论与修订原因，不静默删除负结果。

导师进度检查会读取默认分支和开放 PR。自动工具只提示证据缺失、更新间隔和待审事项，不能证明实验真实性或代替导师复现。
