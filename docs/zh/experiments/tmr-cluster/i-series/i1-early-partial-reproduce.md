
# i1 early / partial 实验复现

2026-12-07。结果解释见 [实验报告](i1-early-partial-results.md)。

## 环境与来源

- runtime 原点：`hw-native-sys/simpler@b830d6640f2ef31b4df3e5931051f7e0eb4a8f1f`。
- 目标板：Ascend910B2，物理卡 6 / 容器 ACL 0，24 C / 48 V，CANN 9.0.0。
- 固定 PTO-ISA 由该提交 `pto_isa.pin` 决定；每个 worktree 独立构建，禁止复制另一版本的 .so 或 aicpu.bin。
- 首先核对本目录对应的 `official-results/i-series-i1-20261207-card6/SHA256SUMS`。
  SDK/AICPU 包不随实验包分发；本机私有依赖已准备在 `/data/i-series/sdk/aicpu-910b`。
- 两个 venv 的包版本清单均保留：除 editable 路径外，filelock 为 i0=4.3.2、i1=4.3.3；
  torch、构建器等其余 freeze 项相同。filelock 用于编译缓存锁，不在设备调度或被统计的 chip.run 内。

## 恢复源码

在干净的同一 runtime 提交上，先解压 `new-runtime-files.tar.gz` 到 runtime 根目录，
再用 `git apply runtime-tracked.patch` 应用已跟踪文件的修改。新文件不包含在 tracked patch 中，不能遗漏。
`harness-sources.tar.gz` 的根路径是 `examples/...`，解到 `/data/i-series` 后得到控制器和原生 no-op 提示 fixture。

现有本机布局：

```text
/data/i-series/i0-shared          干净原生 worktree，禁止改写
/data/i-series/i1-priority        i1 实验 worktree
/data/i-series/compiler-source    提供本机 resource loader
/data/i-series/examples/i1_early_partial
/data/i-series/examples/i1_build_support
/data/i-series/results/i1-20261207-card6
```

控制器显式绑定这些路径和物理卡 6。换目录/板卡时先修改脚本常量和能力检查；
不要把别的物理卡结果混入既有结果目录。已有成功任务会跳过，已有失败会报错；
重新实验必须用新的结果根目录，避免将缓存的旧成绩误作复跑。

## 构建

先在各 worktree 建独立、带 system-site-packages 的 venv，并按保留版本清单安装开发依赖。
以下是本机 i1 增量构建命令；原生构建在 i0 自己的 venv/worktree 内完成：

```bash
cd /data/i-series/compiler-source
source .claude/skills/testing/load-env.sh
source /usr/local/Ascend/cann-9.0.0/set_env.sh
export CMAKE_BUILD_PARALLEL_LEVEL=2 MAX_JOBS=2
export SIMPLER_BUILD_RUNTIMES=tensormap_and_ringbuffer
export PYTHONPATH=/data/i-series/examples/i1_build_support
/data/i-series/i1-priority/.venv/bin/python -m pip install --no-build-isolation \
  -e /data/i-series/i1-priority --config-settings=build.targets=build_package_a2a3
```

`sitecustomize.py` 只在构建器侧将 multiprocessing/affinity 限到 2 CPU，防止子 CMake 越过作业上限；
它不是调度器行为开关。板上控制器会清掉该 PYTHONPATH。

## 正确性与标定

先跑 CPU MIX admission / dispatch diagnostics / early completion 目标和 standalone selector。
CMake 配置应显式指定 i1 venv 的 Python3_EXECUTABLE，避免误选缺少 simpler 的系统 Python。
本轮具体 red→green 编译/运行日志已放在 raw-evidence 中。

板上原生 scene 测试在分配设备之前使用 `Class.compile_chip_callable('a2a3')` 预编译。
`run_jobs.py` 负责真实芯片检查、串行执行、独立 CANN/host 日志、输出采集与退出状态；
`ASCEND_AICPU_PATH` 指向上述私有 SDK。若 task-submit 可用，必须按仓库规则改为一 case 一提交；
当前机器不存在该工具，unlocked 标记已写进每个 command.json，不能伪装成独占结果。

1. `run_jobs.py` 的 main 跑 smoke 和三个 calibration_sweep 会话。
2. `analyze_calibration.py` 汇总经验范围；`emit_model.py` 生成 calibration.h。
3. 重编译全部 probe orchestration（原生用 baseline fixture 的 no-op hint_adapter）。
4. 对 7 个最终诊断用例分别调用 `run(..., ['--enable-chip-swimlane','3','--enable-dep-gen'])`。
   `analyze_diagnostics.py` 核对 claim ranges、依赖、完整输出和实际提升；失败单独列出而非删除。
5. 跑原生 `TestSpmdMultiblockMix::Case1` 与
   `TestPagedAttentionUnrollTpushPop::SmallCase1`；`analyze_upstream.py` 汇总协议回归。

诊断用 `--rounds 1`；不要用多轮开关声称采到多轮泳道，现有框架会在多轮时禁用设备诊断。
正式模型/阈值在性能前冻结，`frozen-fingerprints.json` 绑定源码、probe 和当前运行二进制。
旧的 calibration/initial/fit-guard 版本指纹另外保留，不能将它们都叫作最终运行版本。

## 普通性能

```bash
cd /data/i-series/compiler-source
source .claude/skills/testing/load-env.sh
/data/i-series/i1-priority/.venv/bin/python /data/i-series/examples/i1_early_partial/run_performance.py
/data/i-series/i1-priority/.venv/bin/python /data/i-series/examples/i1_early_partial/run_formal.py
/data/i-series/i1-priority/.venv/bin/python /data/i-series/examples/i1_early_partial/analyze_performance.py
```

pilot=cycle0，正式=cycle1..6；全部参数见 performance-protocol.json。
每段 12 次调用，前 2 次显式作为预热；严格按 pid/invocation_id 和 segments.json 对齐，
保留失败和全部原始值，不按最快值选轮。顺序在同一 Worker 内串行执行，不在同卡并发多个进程。
bootstrap 的统计单位是独立配对轮，不能用 1,500 个调用伪造独立样本量。

短前驱补充使用 `run_shortroot.py` 和
`analyze_performance.py performance-shortroot`；单独目录和汇总，不混入正式主矩阵。
不改 runtime、kernel 或冻结模型，只将已有 C8 条目的 root_reps 代入同一编排。

报告生成器 `write_reports.py` 校验正式 6 轮和 1,500 次测量均已完成后才写最终双语报告。
raw-evidence 保留 command/exit、真实板型、日志、capture、red/green 单元测试、两个板上失败、
缺陷源码、全部版本指纹；成功结果不能覆盖失败目录。

## 后继跨度修正的独立组

`harness-sources.tar.gz` 还包含 `examples/i1_span_fixed`，保留原始成本表并增加后继 block 数对应的 tail 表。
原始 span 的 root/runtime/probe 指纹不覆盖这份补充 fixture；新增指纹为 `span-corrected-source-fingerprints.json`，
元数据表为 `span-correction-model.json`。未更改运行时或计算 kernel。

先在两个独立 venv 里分别预编译 `test_span_i1.py` / `test_span_native.py` 的 `TestI1.compile_chip_callable('a2a3')`。
`test_successor_span.cpp` 在原始 calibration.h 上先失败，在补充 header 上通过；red/green 日志均保留。
运行 `run_span_corrected.py` 得到 2 组诊断与 6 个独立 i1 会话，
再用 `analyze_span_corrected.py` 分析同会话 corrected / original / FIFO / overlap / tail，
共 300 次保留测量与 60 次预热。这组没有新原生基线，不能标成相对 Native 的配对改善。

短前驱脚本使用修正后的 fixture，同样保留三类负载的独立 pilot，另加一组短前驱 MIX level-3 诊断。
正式矩阵、跨度修正组和短前驱组分别保存，不能重叠统计；最终报告同时展示不改序的 overlap 对照。
