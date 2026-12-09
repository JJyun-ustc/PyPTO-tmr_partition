# i1 自动提示与 Qwen3-14B decode：阶段结果

2026-12-07 采集，2026-12-08 补完原型验证。物理 NPU6 / ACL0，Ascend910B2，CANN 9.0.0。仅 i1 扩展。
本轮按停止条件收尾：A/B 通过，编译器受限原型和原始标定已验证，但完整 Qwen 自动提示目标
尚未实现，E 未执行。以下明确区分已验证能力与未完成工作。

## 已完成的板上验证

| 项目 | 结果 |
| --- | --- |
| A：新建 b830d664 原生 Shared | 独立构建；完整 40 层 golden、全部 KV 写回校验通过 |
| A：普通计时 | 单独进程，20 轮，关闭 swimlane/dep-gen |
| A：独立 level-3 + dep-gen | golden 通过，10,604 个计算任务、19,208 个分量、23,605 条边 |
| B：8B ABI/选择器移植 | 96 项 CPU 回归 + 10 万次随机选择器安全检查通过 |
| B：MIX | 独立板上 level-3/dep-gen 回归通过 |
| B：Qwen hint-off | 完整 golden 与 20 轮普通计时通过，37 个计算产物 hash 与 native 一致 |
| D：原始采集 | 3 个独立 level-1 session 完成，任务集合、分量数、产物 hash 一致 |

板上每次只跑一个 case。无 `task-submit`，均记录为串行 **unlocked**，不宣称独占。
官方 attention extern 的 sync-start 和内部 barrier 保留，40 个 attention 任务跳过提示。
旧 i0/i1 工作树与 `/data/i-series/results/i1-20261207-card6` 保持只读。

普通计时的去前两轮中位数如下；两臂各一个独立 session，**不是配对性能实验**：

| 指标 | native | hint-off | 描述性差值 |
| --- | ---: | ---: | ---: |
| device wall | 35.770 ms | 35.962 ms | +0.54% |
| effective（O∪S 时间范围） | 35.368 ms | 35.572 ms | +0.58% |
| host wall | 37.062 ms | 37.263 ms | +0.54% |

不能据此声称 hint 的固定开销是 0.54%，也不能声称 hint-on 有/无端到端净收益。
20 轮原始值、全 20 轮统计与去前两轮统计均保留，没有按结果挑轮次。
level-3/dep-gen 的 device wall 约 2.17 秒，明显受诊断影响，未进入性能或服务成本标定。

## 标定揭示的主要问题

level-1 原始记录覆盖全部 10,604 个计算任务和 19,208 个执行分量。
依 dep-gen 的 kernel tuple、block 数及 tensor dtype/shape/stride，可形成 36 组临时签名。
每组分别保留三个 session，使用 `L=min(session P10)`、`M=合并样本 median`、
`U=max(session P90)`。attention 仅统计完整联合任务 span，不伪造 C/V 配对 block 时间。

以下单位均为 μs，完整 36 组见原始结果中的 `calibration/empirical-costs.csv`：

| 任务 | B | 单 block L / M / U | 整任务 span L / M / U |
| --- | ---: | --- | --- |
| q_proj | 50 | 21.54 / 23.58 / 26.12 | 66.88 / 70.97 / 74.35 |
| gate_proj | 6 | 36.88 / 39.09 / 43.84 | 50.11 / 124.45 / 156.45 |
| gate_proj_2 | 6 | 38.04 / 39.99 / 42.81 | 42.88 / 83.62 / 253.77 |
| 联合 attention | 24 | 不拆分 | 301.50 / 304.73 / 310.95 |
| dcr_xgamma | 5 | 3.30 / 3.62 / 4.02 | 3.76 / 4.06 / 4.32 |

单 block 时间相对集中，并不意味着整任务 span 稳定。后者包含第一分量开始后，
其他 block 等待资源、分批领取和派发的时间。把这种已含调度竞争的 span 当作可跨场景
迁移的固有服务成本，会让模型重复吸收负载影响。以上区间是经验区间，不是严格最坏界。

统一 q=20.48 μs 时，2,243 个任务（21.15%）的 block 下界量化为零。
这属于编码分辨率问题，不能靠缩窄实测区间来解决。

成本表**没有冻结，也没有交给调度器**：dep-gen 不序列化 scalar 实参，临时 tensor
签名可能合并不同 scalar 变体；`seq_lens` 形状 `[16]` 不能证明内容是 3500。
尚未解决 exact cost key 与 workload guard，因此不能把“轨迹中观测到全部变体”写成
“编译器已获得全部可用标定”。其他 batch/seq 没有标定，必须 unknown。

## 保守 rank 的离线可分性

只用于诊断解释：在本轮观测到的 WAIT 关系图上，用临时经验成本计算下游区间。
其中有 81 个被边引用但未序列化为 task 对象的辅助 ID，分析补充占位节点；辅助节点
服务和边延迟在这项敏感性分析中乐观设为零。它既不是静态证明图，也没有用于
生成板上调度提示。

| q | 可编码非 attention 任务 | 同 ring/核型、向后 W32 的任务对 | tail 可严格提升 | full 可严格提升 |
| --- | ---: | ---: | ---: | ---: |
| 20.48 μs | 10,564 | 266,629 | 0 | 0 |
| 0.64 μs，仅编码敏感性 | 10,564 | 266,629 | 0 | 0 |

full 比较已采用有利于候选的 partial-claim 状态：队首只剩一个 block，候选保留全部 B。
该枚举还没有要求两任务独立、同时可领取、有资源竞争或进入同一个捕获 batch，因此
它**不是实际 pop 机会数**。统计没有提供逐 pop 的完整候选集合，实际 pop 覆盖率为
未测，不用 scheduler `tasks_processed` 冒充候选分母。

这表明当前完整 tail 区间模型没有显示出可用的严格提升信号；不能把它升级为
“所有输入或所有其他模型都不可能获益”的结论，更不能替代实际 hint-on A/B。

## 编译器原型及证明边界

新工作树中已新增 `DeriveTaskPriorityHints`、`TaskPriorityModel` / PassContext 传递、
Call/Submit 共同派发路径的提交前赋值、bindings/stubs 与测试。85 项定向回归、176 项
相关依赖/scope/codegen 回归均通过；随后新增的 2 项完整默认 pipeline 集成验证也通过，
覆盖普通与 IR dump 路径的模型传递和自动发 hint。
静态小例子的两条自动 hint 通过新 i1 runtime 头文件下的 C++17 语法编译，删除这两条
赋值后生成代码与原版完全一致。成本是明确标注的合成单元测试输入，不是 Qwen 实测成本。

固定 pypto-lib `45be52c1`，用 20 个官方输入描述创建 meta tensors，完整 40 层
specialize/lower 与 orchestration codegen 成功。结构审计为 49 处 task/辅助调用点、
9 个循环、5 处 AUTO 调用点、36 条未解析局部 producer 的依赖，`closed=0`。
约 4.01 秒是 metadata specialization/lowering 的总 host 时间，不是 pass 增量开销
或设备性能。该证明边界检查独立于成本表；即使补上成本，当前原型仍拒绝发出全链 hint。
这次没有分配真实 fixture，也没有执行重新生成的计算 kernel。

递推为 `rank(v)=joint_span(v)+max(edge+rank(successor))`，但 hint 只存后继 tail，
因为 runtime 另加剩余 block 服务项。未知后继向前传播；无效成本、溢出、动态 key 回退
domain 0。sync-start 与 dummy/fence 不发提示。MIX 只发一个任务级 hint。

初版只证明闭合直线 MANUAL 图，尚不证明 TaskId 数组、循环携带、条件分支和剩余
AUTO/TensorMap hazard。不会因为收到了部分 compiler edges 就把图当成完整图。
`task_priority_proof_summary` 可在没有成本表时单独检查结构证明边界。

early delay 也不能把“前驱全部领取”当作“前驱已开始”：若直接前驱还有自己的前驱，
其 release wait 未证明，填 255 并保留 early FIFO；只有 root producer 才使用完整
joint span 的保守经验估计。partial claim 的 CAS、固定参考并行度与稳定旋转均沿用 i1。

观测图有 10,561 个 MANUAL 计算任务、43 个 AUTO 计算任务；边来源为 23,521 条
explicit、83 条 creator、1 条 TensorMap。**所有计算任务的下游闭包（含自身）均包含 AUTO 计算节点**。
所以“99.6% 任务在 MANUAL”不能推出“99.6% 完整 tail 已证明”。初版证明器的完整 Qwen
链覆盖仍不能宣称可用；40 层仿射模板也尚未证明。此为当前实现边界，不是静态分析理论
上不可能处理该图的判断。

## 尚未完成和停止判定

未完成 Route B 提示注入、Route A 重新生成后的板上 golden，以及 native/off/
tail-only/full/overlap 配对性能实验。因此没有 hint-on 顺序变化、实际提升/领取次数、
被越过任务延迟或 bootstrap 净收益结论，也不把旧 i1 probe 或另一工具链的数据补进来。

根据本轮结构证明缺口与严格区间提升信号为零的证据，已停止追加 hint-on 板上试验，
按用户给定的“可证覆盖低/区间不可区分”停止规则收尾。
不会把临时签名表伪装成已冻结成本模型，也不会用 median 替换区间来凑提升。

下一步若重新立项，应先解决 TaskId 数组/循环 carry 和 AUTO 边完整性证书、
scalar/content guard，再考虑证明共同下游后缀后在同一比较域内抵消它。
不能在没有共同后缀证明的情况下任意截断全局 tail。当前不加入 i2/i3。

## 证据与失败保留

原始结果：`/data/i-series/results/i1-auto-qwen-20261207-card6`。
仓库内副本见 [归档校验清单](../../../../../official-results/i-series-i1-auto-qwen-20261207-card6/SHA256SUMS)，
包含原始证据压缩包、源码 patch、关键摘要与冻结指纹。
源码：`/data/i-series/i1-auto-runtime`、`/data/i-series/i1-auto-compiler`，均为新分支。
native/hint-off 的 wheel、安装产物 hash、每次命令/板卡状态、golden、日志、原始轨迹、
三次采集、临时成本与离线分析均保留。

已保留的环境/原型问题包括：预检误用物理卡 0、首次缺 cloudpickle、native 诊断目录
定位错误（从原始 SDK 输出恢复副本，不改旧日志）、同版本 wheel 被 pip 跳过
（板上 B 开始前强制安装并核验三项实际产物）、DataType 强转语法错误及依赖安装修复。
这些没有被静默删掉。完整复现边界见 [复现说明](i1-auto-qwen-reproduce.md)。

最终按起始清单复核了 11,243 个文件，旧 i0/i1 的已记录源码与旧结果文件内容、文件清单均无变化。
