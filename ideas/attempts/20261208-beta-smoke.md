# Beta A100 基础功能测试与修复

- 日期：2026-12-07 至 2026-12-08
- 状态：完成
- 类型：基础功能检查；不属于方法效果实验
- 代码基线：`b29c90068ade6c3937dac124bacd5f20f4970afd`；12 月 8 日验证包含随本记录一起发布的路径、依赖和测试入口修复。

## 实际观测

- 初次 portable 测试 35 通过；历史测试 73 通过、3 项旧配置路径读取失败。
- 修复后 Beta 上 portable 测试 35 通过；历史测试 76 通过、6 项依赖旧环境/外部数据的验收测试显式跳过。
- 基础 requirements 正常安装，移除临时安装的 HeavyBall 后 `pip check` 无冲突。
- GPU 短训练、checkpoint 保存/重载和推理通过；修复后的包装脚本完成 MMoE GPU 小数据训练与最终评估。
- 初次还验证了 12 个模型/变体的 CUDA 参数更新、11 个 baseline/骨干的 CPU 小数据训练，以及 Native LOOM GPU 小数据训练；6 个 portable 消融变体的单 seed 汇总正常。

## 证据与访问

本记录为维护者执行的基础验证摘要，不是学生提交。原始日志、配置及复跑脚本由维护者保存在测试归档 `loom-smoke-20261207` 中；未将机器私有路径和完整产物上传公共仓库。需要独立复查时向维护者申请访问，不能将本摘要视为公开可复现的完整证据包。

修复后归档中的 `portable-tests.log` 为 35 passed，`research-tests.log` 为 76 passed / 6 skipped，`environment.log` 包含 No broken requirements found，`status.log` 为 ALL_CHECKS_PASSED。

## 结论边界

合成小数据执行成功，不构成真实数据集效果、四 seed 稳定性或吞吐收益的证据。未验证可选 HeavyBall 优化器、全新隔离环境、DDP 或完整训练。初次失败、环境绕过与后续修复均保留在详细记录中。
