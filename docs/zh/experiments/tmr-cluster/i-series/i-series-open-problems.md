# i 系列：跨实验的主要问题

日期：2026-12-09。状态：原型研究；没有通用性能结论。
本页汇总 i0/i1 实验与 Qwen 自动提示原型之后仍然存在的问题。详细证据见各结果与复现文档；本页只做跨实验的简版视图。

## 已经成立的部分

- i1 协议适配正确：ready/early/partial/PENDING、MIX、sync-start 旁路；96 项 CPU 集成用例、10 万次选择器场景、10 个最终诊断用例、2 个上游非 sync 回归均通过。
- 8 字节 hint ABI 与选择器保持原有 payload/descriptor 布局；Qwen hint-off 的 37 个计算 hash 与 native 一致。
- 后继 span 低估是真实缺陷：原始 full-R 的 bridge 组回退 +3.29%；按实际后继 block 波数展开后，full R 相对 i1 FIFO 约 -0.08%，tail-only 约 -0.97%。
- 编译器原型（pass、PassContext 模型、codegen、bindings、测试）可编译；Qwen 完整 metadata lowering/codegen 成功。

## 主要问题

1. **完整动态图不可静态证明。** Qwen 有 10,604 个计算任务：10,561 个 MANUAL、43 个 AUTO。每个计算任务的下游闭包（含自身）都包含 AUTO 节点。另有 36 条未解析局部 producer、9 个循环、5 处 AUTO 调用点；证明结果为 `closed=0`。MANUAL 占比高不等于完整 tail 覆盖率高。
2. **成本信号不可识别。** 标定得到的任务 span 包含排队、部分领取与派发：例如 `gate_proj` 单 block 为 36.9–43.8 µs，但整任务 span 为 50–156 µs。把 span 当作固有服务时间，会把当时的负载腌进模型。36 组临时 tensor 签名缺少 scalar/content guard；`seq_lens` 的形状 `[16]` 不能证明内容是 3500。
3. **区间不可分。** 在观测到的 Qwen 图上，266,629 个同 ring/mask 的任务对，在旧的对称规则下，q=20.48 µs 与 q=0.64 µs 时，tail-only 与 full 区间的严格提升数都是 0。21.15% 的任务 block 下界量化为零。实际 pop 覆盖率尚未测量；离线任务对不是机会数。
4. **行动器机会集受限。** 选择器最多看 pop 出来的前 8 项，要求同 shape/ring/mask，一次 pop 最多提升一个，且不能抢占。更精确的评分不能创造机会。
5. **端到端收益未证明。** hint-on 板上实验（checkpoint E）没有执行：没有顺序变化、提升/领取匹配，也没有配对 bootstrap 结果。Qwen hint-off 相对 native 的 +0.54% 只来自一个 session，是描述性的。微基准里 tail-only 在纯 C/V 上有小幅收益，但 MIX 回退；短前驱 pilot 中 i1 FIFO 本身在 bridge 上相对 native 慢 +12.20%。
6. **运行时信息不是全局 tail 的来源。** 消费者在生产者的完成之前不会执行，因此不能用完成/进度去扣减 tail。运行时只能在生产者仍排队时，因新发现消费者边而抬高一个下界；它无法证明上界。
7. **编译器原型的证明边界很窄。** 只覆盖闭合的直线 MANUAL 图。分支下界目前用 max（不安全）；每任务完整性被折叠成一个全局 `closed` 标志。TaskId 数组、循环 carry、条件分支与 AUTO 闭包都未证明。

## 下一步

1. 修 soundness：每任务下游完整性、分支 min/max、0xFFFF 上界哨兵、固有服务标定、精确 cost key；输出每任务覆盖率矩阵，而不是二值 `closed`。
2. 在现有 Qwen trace 上重算非对称机会普查：候选下界 vs 完整前缀上界。这是最便宜的 go/no-go，不能直接复用旧的对称 0/266,629 结果。
3. 对固定 shape 的 Qwen decode 评估 profile-guided 精度：包含 AUTO 边的实际 DAG、把排队等待与执行分开、40 层递推、交叉验证与 trace-driven 模拟。
4. 先测量运行时 floor：生产者排队期间新发现消费者边能抬高多少下界。窗口未测量之前不修改选择器。
5. 之后再跑配对的微基准与 Qwen A/B；对 native 的主比较，置信区间必须排除 0。
6. i2 观测与 i3 反馈本轮仍不做。

## 不要做

- 把 unknown 当 0，或声称精确 makespan / 精确 tail。
- 把观测 span 当固有服务时间，或用完成进度扣减 tail。
- 把离线任务对数当实际 pop 机会。
- 在覆盖率证明之前把 hint 扩到 16/24 字节。
- 把部分原型说成端到端收益。
