# i 系列：Shared 基线、AIC/AIV/MIX 与元数据调研

日期：2026-12-03。范围：独立环境、论文与源码调研、少量特征观察、待审方案。
**没有实现新的调度策略，也没有复用旧实验作为新方案的收益结果。** 完整设计见 [plan.md](plan.md)。

## 1. 基线与“非 sync-start”的准确含义

新目录 `/data/i-series`，独立 Git clone、venv、PTO-ISA 与本地构建产物；旧实验实现与既有结果文件未修改。
运行时工作树 `/data/i-series/i0-shared`，分支 `i0-shared-20261203`。

| 项目 | 冻结版本/状态 |
| --- | --- |
| 社区上游运行时 | `hw-native-sys/simpler`，`b830d6640f2ef31b4df3e5931051f7e0eb4a8f1f` |
| 社区上游编译器源码 | `hw-native-sys/pypto`，`1a4dad161ff8b1baf911e09011c9377b0f9ea46c` |
| 编译器自带 runtime pin | `459ce7c2f1951d654367ebdd613dd4a19c8b6dce`，与上行运行时 SHA 不同 |
| PTO-ISA | `01439aa71c1affc1751d60efa55324978bcfc533` |
| 板卡 | 物理卡 3 / ACL 逻辑 0，Ascend910B2，24 AIC、48 AIV |
| 软件 | CANN 9.0.0，npu-smi 26.1.1，Python 3.11，独立 torch 2.5.1 |
| 平台配置 | `Ascend910B2.ini`：L2 201326592 B（192 MiB）；不是每个核组独享 192 MiB |
| 已构建 | 原生 `tensormap_and_ringbuffer` 的 a2a3 onboard runtime；源码无修改 |
| 未验证 | 当前编译器到最新运行时的完整前端端到端组合；本次 probe 为手写编排 |

“原始 Shared”在本系列中指冻结社区上游原生共享就绪队列/领取策略，
不携带此前分区、队列多头比较、QKV 模型、继承快照等实验补丁。
它包含上游后续修复，因此不是旧实验历史 SHA 的二进制复刻；不能用旧表与本轮直接计算加速比。
`hw-native-sys` 是社区上游；Huawei/GitCode 原版 PyPTO 是另一套实现，文档不能混用。

最新原生 Shared 仍**支持可选 sync_start**，普通 `LaunchSpec.require_sync_start_` 默认为 false。
当前编译器 `pl.spmd(..., sync_start=False)` 也默认不启用。
[MIX 拆分文档](https://github.com/hw-native-sys/pypto/blob/1a4dad161ff8b1baf911e09011c9377b0f9ea46c/docs/en/dev/passes/26-expand_mixed_kernel.md)
明确区分单任务的 C/V 子槽与多 block 同步准入。

所以可以直接以最新原生 Shared 运行普通非 sync-start 工作；
**没有查到可以据此宣称“所有任务完全移除了 sync-start”的同族版本**。
上游 Qwen 手写协作 kernel 仍显式申请该合同，不能擅自关掉 barrier 要求。
[LaunchSpec 定义](https://github.com/hw-native-sys/simpler/blob/b830d6640f2ef31b4df3e5931051f7e0eb4a8f1f/src/a2a3/runtime/tensormap_and_ringbuffer/runtime/submit_types.h)。

另有独立的 O→S 串行启动开关 `SIMPLER_TMR_SERIAL_ORCH_SCHED_ENABLE`；本次原生日志显示 disabled。
它与任务级 sync_start、MIX 内 TPUSH/TPOP 同步是三件不同的事；报告不把它们统称为同步启动。
当前原生 Shared 已有按资源形态划分的共享就绪队列，这也是本次冻结上游的一部分，
不代表旧实验 Shared 的队列拓扑逐字节相同。

## 2. 执行单元、交互和应观察的现象

| 类别 | 实际行为 | 对决策的含义 |
| --- | --- | --- |
| AIC | 矩阵计算也含搬运、标量控制与本地存储管理 | 类型不能直接等同 compute-bound，要看 tile、dtype、数据重用和执行时长 |
| AIV | 元素计算、归约、gather、布局转换；某些框架还承担通信 | 类型不能直接等同 bandwidth-bound，间接访问与依赖等待可能主导 |
| MIX | AIC 与一个/两个 AIV 组成资源/协作合同，执行不同指令流 | 要描述各分量、配对及通道；不是第三种物理计算引擎 |
| 多 block | 多个 block 的任务级工作，实际可分多波执行 | work 与 span 分开；普通分波与同步 gang 准入分开 |

需要区分四种“局部”：1C2V 物理配对组、一个 S 线程的核组集合、AICPU CPU cluster、
硬件缓存/存储域。它们不能互相替代；目前没有证据支持“同一个 S 就一定享受更好的 L2 局部性”。

任务间依赖由参数方向、tensor 区间和显式 TaskId 边决定。
生产者未完成时消费者不合法就绪；调度权重不能绕过这个约束。
MIX 内部还可能有数据与 credit 通道：TPUSH 发布就绪数据，TPOP 等待并消费，释放规则依接口/架构而异。
A2/A3 上 GM pipe 与 A5 的片上路径不同，不能把 A5 的通信成本直接移植。
[PTO TPUSH 文档](https://www.hiascend.com/document/detail/en/CANNCommunityEdition/910/compiler/ptoisa/docs/isa/TPUSH.md)。

Shared 完成路径区分**单个分量/core 完成**与**整个逻辑任务完成**：
核资源可随分量结束回收，但下游任务必须等对应整任务合同满足。
因此不能将长 C/短 V MIX 视为整个 1C2V 组在同一段时间里完全不可用；也不能因 V 提前结束就释放整个任务依赖。
依据为冻结版本 `runtime/scheduler/scheduler_completion.cpp` 与 `scheduler_dispatch.cpp`。

## 3. 文献：可以借鉴什么，不能外推什么

以下均为论文原文、作者机构或上游一手资料。近年的预印本/工作坊论文与成熟期刊结果分开看待。
不把论文报告的加速倍率当成本项目的预期收益。

| 文献 | 与问题相关的机制 | 本系列采用的启示与限制 |
| --- | --- | --- |
| [HyperParallel-MoE，2026 预印本](https://arxiv.org/html/2605.23764v1) | 将 MoE 化为 C/V tile taskflow，静态次序与事件同步，AIV 驱动通信 | 编译稳定结构有价值；它是特定 A3/MoE 框架，不能替代通用动态别名处理 |
| [AscSpMM，2026 预印本](https://arxiv.org/html/2611.11823v1) | AIV 做稀疏索引与数据整理，AIC 做规则矩阵计算，双槽 ring pipeline | 元数据需反映角色、稀疏分布和通道深度；910B3 的结果不能直接套到本卡 |
| [TileMoE，VISA 2026 工作坊](https://visaworkshop.github.io/2026/papers/VISA2026-04-P067-Zhang.pdf) | 阶段改变角色，根据就绪与进展分配 tile，及早开始归约 | 支持阶段信息与低频进展反馈；A5 数据通路与 EP 配置不能迁移为 910B 时延模型 |
| [HEFT/CPOP，2002](https://ieeexplore.ieee.org/document/993206/) | 静态 DAG 向上 rank、异构成本与关键路径 | 借关键性优先级；不在热路径维护精确 earliest-finish 仿真 |
| [PaRSEC，项目与原始论文入口](https://icl.utk.edu/parsec/) | 参数化紧凑 DAG，可分布式查询依赖 | 规则任务族适合模板+参数，避免每次复制全图；动态未知需回退 |
| [StarPU，2011](https://onlinelibrary.wiley.com/doi/10.1002/cpe.1631) | 数据管理与异构任务性能模型 | 模型要有适用域与训练成本；不说明微秒级任务适合复杂在线选择 |
| [FlashInfer，2025](https://arxiv.org/html/2501.01005v1) | plan/run 分离，根据当前长度建立负载映射并复用 | shape/长度往往需编排期才有；借分层设计，不能照搬 GPU/CTA 成本 |
| [Roofline，2009](https://dl.acm.org/doi/10.1145/1498765.1498785) | 运算强度与计算/带宽上限 | 区分逻辑字节与实际层级流量；不是逐任务完工时间预测器 |
| [Heartbeats 反馈控制，CDC 2010](https://dspace.mit.edu/entities/publication/ca53469c-5cdd-47c9-bca3-f9f1b9c5111f) | 用进展率观测资源压力，将传感与动作分离 | 借粗粒度、有界反馈；不把通用控制模型直接当作 NPU 每 tile 控制器 |

综合判断：优先把**依赖/角色/时间档/数据交换**前移到编译和编排，
保留 Shared 的动态资源利用；局部反馈只负责持续偏差。
静态信息能减少决策成本，但不能预知实际带宽争用、动态路由和全部真实依赖。
这是由资料形成的设计推断，仍需 i1—i3 验证。

## 4. 当前元数据在哪里产生

1. `ExpandMixedKernel` 确定 C/V 函数与共享参数 ABI；显式 AIV 分裂决定槽位和通信。
2. `MemoryReuse` / `AllocateMemoryAddr` 得到 scratch 与布局约束；FLOP/逻辑字节还需按操作公式提取。
3. `DeriveCallDirections` 得到读写方向；`AutoDeriveTaskDependencies` 在明确启用时保守推导可证明依赖。
4. 编排知道实际 shape、循环次数、分支、view 区间与 TaskId；TensorMap 建实际边与就绪关系。
5. S 已拥有本地 CoreTracker、领取/完成/回收事实；这些事实供正确性使用，没必要复制成跨 S 一致快照。

[依赖推导 pass 原文](https://github.com/hw-native-sys/pypto/blob/1a4dad161ff8b1baf911e09011c9377b0f9ea46c/docs/en/dev/passes/47-auto_derive_task_dependencies.md)
明确对未知 alias/区间/控制流保守回退。
当前 pass 能力不是“编译时完全知道任意动态 DAG”；未来参数化关键链模板也不是现有已实现功能。

所谓缺少 span，是缺少“剩余依赖链至少还要串行经过多少工作”的信息，
不是少记录一次队列长度或单 kernel 耗时。
例如两个都约 10 µs 的就绪任务，一个后面还有 100 µs 串行链，另一个是叶子；
若只比较自身耗时，就看不到前者的紧迫性。
建议对规则模板给粗粒度剩余关键链档，动态不明给 unknown，避免全图在线分析。

## 5. 板上特征观察与证据口径

本次观察是理解执行合同，**不是新策略的性能评价，也不是完整模型实验**。
运行时未修改，外部 probe 仅改变手写编排；计算核直接使用冻结上游的矩阵/向量例程。
每个主用例 64 个独立工作项，tile 为 128×128 FP32。
全部普通 probe 的 sync_start=false，输出先以 NaN 污染后做完整 golden。

矩阵每 tile 约 4.19 MFLOP、逻辑读写 192 KiB；add/mul 每 tile 16K 元素运算、逻辑读写同为 192 KiB。
这些是操作数工作量，**不是实测 HBM 字节或带宽**。
相同 buffer 在多轮间复用，存在热缓存影响；本轮未做系统性的 cache 内外 footprint 扫描，也没有稀疏/网络通信覆盖。

<!-- RESULTS_BEGIN -->
九组主用例全部通过。9 次诊断共核对 **1,152 个分量窗口**；另有 **45 个普通计时样本和 18 个预热样本**，逐轮做输出校验。原生日志完整，dropped/pending 均为 0。

| 用例 | 逻辑任务数 | 普通 device_wall p50 / p95（µs） | 普通有效 O∪S p50（µs） |
| --- | ---: | ---: | ---: |
| aic_only | 64 | 530.20 / 575.82 | 146.70 |
| aiv_only | 64 | 525.68 / 565.11 | 153.26 |
| independent | 128 | 610.94 / 629.34 | 196.78 |
| dependency_chain | 128 | 606.48 / 620.50 | 186.18 |
| mixed_balanced | 64 | 588.84 / 608.27 | 159.86 |
| mixed_compute_tail | 64 | 587.04 / 606.30 | 183.48 |
| mixed_vector_tail | 64 | 591.60 / 609.93 | 169.24 |
| mixed_three_lanes | 64 | 582.24 / 618.43 | 177.48 |
| mixed_spare_vector | 128 | 619.94 / 629.82 | 205.92 |

每项普通统计仅 5 个样本、1 个会话，p95 是小样本线性插值，不能作稳定尾延迟结论。
不同用例的工作量/依赖不同，表格不是速度排名，更不是新调度策略的加速比。
probe 每次循环构造统一的 view/参数布局，包含未使用分支的准备工作；不能把其 O 开销直接推广到真实模型。

诊断中得到的具体观察（均含 DFX 探针影响）：

- 独立用例 128 个任务、0 条边；C→V 用例 128 个任务、64 条 TensorMap 边，全部消费者晚于对应生产者结束。
  该依赖链有 64 条彼此独立的链，跨链 C/V 仍能重叠，并非整卡先做完 C 再做 V。
- 相同 4/4 tile 数的 MIX 不是严格服务时间平衡：C/V 分量中位数约 20.32/14.27 µs。
  长 C/短 V（8/1 tile）约 32.24/4.33 µs；短 C/长 V（1/8 tile）约 6.69/20.01 µs。
  说明单一 MIX 类型标签不足以描述尾部形态；这些数值不是稳定服务模型标定结果。
- 加入独立 V 的用例中，64 个独立 V 全在空余 V1 上与同组 C 重叠。
  没有观察到正在参与 MIX 的 V0 在对应 C 结束前被独立 V 复用；不能把“空余第二 V”与“提前结束分量的复用”混同。
- 分量结束时间差也含启动错位，不等于纯空闲浪费；当前记录不能分离通道等待、搬运与算术周期。

### 额外 PMU 观察

独立 C/V 用例分别做 MEMORY(4) 与 L2_CACHE(8) 两次调用，各保存 128 行有效计数，golden 通过。
MEMORY 组中，64 个 C 的 main_read_req 合计 65888，64 个 V 合计 65984；main_write_req 都是 32768。
C 的 L1 请求与 V 的 UB 请求呈现不同模式，但两类都存在主存请求。
这些是原生事件计数，不是字节；没有验证每请求单位及事件覆盖范围，不能转换成真实 HBM GB/s。
L2 组也保留了读命中/分配等原始计数；两组来自不同调用，不能拼成同一次执行的精确带宽/命中率。
本次没有扫描饱和带宽、cache 容量转折点或外部流量负载，MemorySuspect 反馈尚无准入依据。

### 多 block 与真实协作 MIX

上游 `spmd_multiblock_mix::Case1` 通过：5 个任务的 block 数为 2/8/12/24/48，
共 94 block、282 个分量窗口，计数与 golden 一致；48 block 超过 24 个物理组仍能完成。
它们声明同一个完整 INOUT tensor，所以产生 4 条保守串行边；
这证明分波执行可进展，不能当作多个独立大任务并发的性能结论。

上游 `spmd_paged_attention::SmallCase1` 也通过：batch=24、heads=16、context=8192、BF16，
1 个 24-block 1C2V MIX 共 72 个分量窗口；使用上游既有 rtol/atol=1e-2。
源码没有申请 sync_start，三个 GM FIFO 深度均为 2，执行：
`C:QK → V:softmax → C:PV → V:update`，通过 TPUSH/TPOP 往返传递中间结果。
诊断窗口约 216.12 µs；这不是普通计时或纯计算时长。

这给出了当前基线下**真实通信型、多 block MIX 不要求全任务 sync-start**的具体实例，
并不推出任意带全局 barrier 的协作 kernel 都能关闭同步准入。
本次只验证该流水的输出与分量完整性，没有分离各条通道的等待、credit 和搬运周期。
[冻结上游例程](https://github.com/hw-native-sys/simpler/tree/b830d6640f2ef31b4df3e5931051f7e0eb4a8f1f/tests/st/a2a3/tensormap_and_ringbuffer/spmd_paged_attention)。

<!-- RESULTS_END -->

观测流程：先在板外编译；单用例串行执行；诊断调用记录 level-1 chip swimlane 与 deps；
普通计时调用独立跑 7 轮，前 2 轮按预热保留，其余 5 轮只做描述性统计。
当前容器没有 task-submit，采用无分配器锁的串行运行，记录同卡进程状态；不能宣称获得系统级排他锁。

使用原生 `(pid, invocation_id)` 对齐 host trace 的 device_wall；不以 Python/进程耗时代替设备耗时。
新运行时会在退出时删除默认日志 spool，因此显式预绑定持久 native-host 目录并检查 dropped/pending。
首个 smoke 因未预绑定而缺完整计时，保留它但不加入计时统计。
另有编译接口误用和 native 模块导入失败记录，均保留并排除，不算作设备数值失败。

泳道区间仅表示被记录的 kernel 执行窗口，不能当作真实指令管线利用率。
重叠率以区间并集/交集计算，不能把多个核耗时相加后当整卡时间。
带 DFX 的耗时不混入普通时延表；PMU 请求计数没有经过单位验证时不转换为 GB/s。

## 6. 当前结论与尚待验证

- 干净环境与普通非 sync-start Shared 可以建立；保留必要同步合同是正确性要求。
- 现成信息足够先尝试依赖/角色驱动的低成本优先级，无需先维护精确队列状态模型。
- 不继承快照也可行：合法性依旧由原始协议保证；提示过期时回退，不让提示参与正确性证明。
- 是否值得修改 S 次序，取决于已有批次的候选覆盖与净收益；不能仅因模型合理就预设有效。
- 仅凭类型/忙闲无法识别带宽瓶颈，也无法证明物理局部性；这些方向必须先补足目标机器证据。
- 首选路线是 i1 静态元数据、i2 观测成本、i3 有界反馈，逐阶段准入；详见方案。

原始证据在 `/data/i-series/results/i0-characterization-20261203-card3`。
轻量可复查副本及校验清单放在仓库 `official-results/i-series-i0-20261203/`；不含 SDK 或私有二进制包。
