# i1 自动元数据与 Qwen3-14B decode

2026-12-07 采集，2026-12-08 完成原型验证并按停止条件收尾。仅 i1 扩展。

新工作树：`/data/i-series/i1-auto-runtime` 与 `/data/i-series/i1-auto-compiler`。
结果：`/data/i-series/results/i1-auto-qwen-20261207-card6`。
旧 i0/i1 和旧结果保持只读，已保存内容指纹。

Checkpoint A 已通过：原生 runtime 独立构建，官方 40 层 Qwen 完整 golden、20 轮普通计时与独立 level-3 swimlane/dep-gen 均通过。诊断确认 10,604 个计算任务、19,208 个计算分量，记录无丢失；40 个 dep-gen extension slots 不是丢失记录。

Checkpoint B 已通过：96 项 CPU 回归、10 万次选择器随机安全检查、MIX 板上诊断及 Qwen hint-off 完整 golden 通过。37 个计算产物 hash 与 native 一致。普通计时去掉前两轮，native / hint-off device wall 中位数分别为 35.770 / 35.962 ms（+0.54%）；两者各一个独立 session，仅作描述，不能作为配对收益结论。

Checkpoint C 的受限原型已验证：85 项定向回归、176 项相关回归通过，另新增的 2 项完整默认 pipeline/IR dump 集成验证也通过。静态小例子的自动 hint 仅增加两条赋值，C++17 语法编译通过。完整 Qwen metadata lowering/codegen 成功，但有 49 处 task/辅助调用点、9 个循环、36 条未解析依赖，结构完整性为 `closed=0`，尚不能生成可信的完整 Qwen 链提示。

D 完成三份独立 level-1 原始采集；36 组临时 tensor 签名的 L/M/U 已保存，但 scalar/content guard 缺失，成本模型未冻结。当前临时模型在观测关系图的 W32 离线枚举中有 266,629 对候选，严格提升信号为零；该数字不是实际 pop 次数。

本轮按“可证覆盖低/区间不可区分”停止条件结束，保留 Shared。E 未执行：没有 Route B/Route A 的 hint-on 板上结果，也没有配对/bootstrap 净收益结论。完整自动提示目标仍未实现；不能把受限原型验证通过当成全目标完成。见 [结果](i1-auto-qwen-results.md) 与 [复现](i1-auto-qwen-reproduce.md)。

设备为物理 6 / ACL 0、Ascend910B2；无 task-submit，串行 unlocked，不能宣称独占。
官方 attention extern 原有 sync-start 要求必须保留并跳过提示；普通多 block/early/partial 路径继续按 i1 合同。
