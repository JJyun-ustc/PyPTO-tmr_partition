# i1 自动提示 / Qwen 复现边界

本轮原始证据目录为 `/data/i-series/results/i1-auto-qwen-20261207-card6`。
结果解释见 [阶段结果](i1-auto-qwen-results.md)，验证前沿见
[进度](i1-auto-qwen-progress.md)。不要把未执行的 hint-on 或 Route A 当成已复现。

## 环境与源码

| 对象 | 位置 / 来源 |
| --- | --- |
| native runtime 来源 | simpler `b830d6640f2ef31b4df3e5931051f7e0eb4a8f1f` |
| 新 runtime 工作树 | `/data/i-series/i1-auto-runtime`，`i1-auto-runtime-20261207` |
| 新 compiler 工作树 | `/data/i-series/i1-auto-compiler`，`i1-auto-compiler-20261207` |
| compiler 基础提交 | `1a4dad161ff8b1baf911e09011c9377b0f9ea46c` |
| native SDK | 新 runtime 的 `.venv` 中安装的独立 native wheel |
| hint SDK | 新 runtime 的 `build/hint-venv` 中安装的独立 hint wheel |
| 设备 | 物理 6 / ACL0，910B2，24 AIC / 48 AIV |
| CANN / npu-smi | 9.0.0 / 26.1.1 |
| native PTO ISA | `01439aa71c1affc1751d60efa55324978bcfc533` |
| compiler PTOAS | 新目录中独立安装 0.79，wheel SHA 按 `toolchain/versions.env` 校验 |

当前 compiler 原始 gitlink 为 runtime `459ce7c2...`，不能因为两个 Python 包能导入，
就声称它与 b830+i1 runtime pin 已完成对齐。Route A 板上阶段尚未执行，也不混用其
重新生成的计算产物与原有 harvest 的性能。pypto-lib 已取回并固定在 harvest 来源
`45be52c1`，只用于新的 metadata/compiler audit；不是旧二进制复用。

首次构建与后续增量构建都在新工作树完成，没有复制旧工作树 `.so`。CANN/AICPU
工具链位置、wheel 安装日志和实际加载模块位置见 `compile/` 与各 case 的
`native/loaded.json`。不要只用版本号 `simpler==0.1.0` 判断 native/hint 是否装对。

## 现有环境中重新采集

下面会写入一个**新的**结果目录，不能指向冻结证据或旧 i1 目录。先确认没有其他
板上进程；若环境中后来安装了 `task-submit`，应改走其单 case 提交流程。本轮未安装，
每次都记录 unlocked。采集器在每个 device case 前执行 uncached arch precheck、
`npu-smi`、HBM/同卡进程检查，一次只执行一个 case。

```bash
cd /data/i-series/i1-auto-compiler
source .claude/skills/testing/load-env.sh
source /usr/local/Ascend/cann-9.0.0/set_env.sh
export PYTHONDONTWRITEBYTECODE=1
```

使用当前已保存的两个独立 SDK。以下 Python 仅改变实验输出目录，不改变调度机制：

```python
import sys
from pathlib import Path

scripts = Path('/data/i-series/i1-auto-runtime/examples/i1_auto_qwen_calibration')
sys.path.insert(0, str(scripts))
import run_baseline as r

r.ROOT = Path('/data/i-series/results/i1-auto-qwen-reproduce-card6')
assert not r.ROOT.exists()
r.run('baseline/golden', ['--rounds', '1'])
r.run('baseline/timing', ['--rounds', '20', '--skip-golden'])
r.run('diagnostic/native', ['--rounds', '1', '--enable-chip-swimlane', '3', '--enable-dep-gen'])
hint_python = r.RUNTIME / 'build/hint-venv/bin/python'
r.run('baseline/hint-off-golden', ['--rounds', '1'], python=hint_python, stage='hint-off domain0')
r.run('baseline/hint-off-timing', ['--rounds', '20', '--skip-golden'], python=hint_python, stage='hint-off domain0')
for session in range(1, 4):
    r.run(f'calibration/session-{session}',
          ['--rounds', '1', '--skip-golden', '--enable-chip-swimlane', '1'])
```

上面的 `run` 每次启动新进程、单次上传 fixture；它会保留命令、板卡状态、退出码、
日志和该调用新增的输出目录。默认官方配置为 B16、seq=3500、40 层、seed=1234。
已有成功 `exit.json` 时控制器会跳过该 case；这属于续跑，不是新的独立重复实验。
失败 case 不会被自动覆盖。重新采集务必用新根目录和新 case 名称。

检查当前 SDK 的计算身份：native/hint-off 必须与各自已保存的实际安装指纹一致，
且运行日志加载的 37 个计算函数 hash 必须相同。安装同版本 wheel 时 pip 可能跳过；
本轮使用 `--force-reinstall --no-deps` 后核验实际 AICPU、AICore 和 host 产物，
核验通过才进入 B 板上执行。

## 解析与检查

原始目录的解析入口均在新 runtime 的 `examples/i1_auto_qwen_calibration/`：

| 脚本 | 作用 |
| --- | --- |
| `run_baseline.py` | A 与单 case 进程隔离、预检、命令/日志/输出归档 |
| `run_hint_off.py` | B 的 compile/MIX/golden/普通计时 |
| `run_calibration.py` | 三份 level-1 原始采集，检查 A/B checkpoint |
| `analyze_baseline.py` | 解析 STRACE 分组、37 个 hash、20 轮指标 |
| `analyze_calibration.py` | 核对任务/分量/核上不重叠；计算临时组的 P10/M/P90 |
| `analyze_rank_feasibility.py` | 观测 WAIT 图的离线区间敏感性；不是静态证明或真实 pop 覆盖率 |
| `audit_compiler_qwen.py` | 用 meta tensors 做 compiler audit，不分配真实 fixture、不上板 |
| `validate_compiler_smoke.py` | 合成成本的静态小例子，校验只增加 hint 赋值并做 C++17 语法编译 |

分析新根目录时，在同一 Python 进程中先设置 `run_baseline.ROOT`，再通过 `runpy`
执行对应分析器，避免误读默认冻结目录。分析器不把 DFX device wall 当普通性能。
cost CSV 只是临时分组的可读副本；是否可交给编译器以 exact key/guard 和模型冻结状态为准。

## 编译器验证

```bash
cd /data/i-series/i1-auto-compiler
source .claude/skills/testing/load-env.sh
export PYTHONDONTWRITEBYTECODE=1
.venv/bin/cmake --build build --parallel "$PYPTO_BUILD_JOBS"
PYTHONPATH="$PWD/python" .venv/bin/python -m pytest \
  tests/ut/ir/transforms/test_derive_task_priority_hints.py \
  tests/ut/ir/transforms/test_pass_manager.py \
  tests/ut/ir/transforms/test_pass_pipeline.py \
  -n "$PYPTO_TEST_JOBS" -q
```

新增 pass 在 `LegalizeGraphBoundary` 后、`MaterializeRuntimeScopes` 前，晚于
directions/dependencies。不能把 scope 包装后的调用点计数直接当成动态 10,604 任务
或实际 pop 次数。成本 key 应在该 pass 阶段采集；后续 lowering 的 compiler 配置与
最终 kernel hash 必须一起绑定到标定清单。

完整 Qwen metadata audit 使用 `compile/qwen-input-metadata.json` 的 20 个输入描述，
其来源是本轮 native SDK 的官方 `param_specs()`。这些 torch meta tensors 只携带
shape/dtype，不分配约 38 GiB 的真实 fixture，也不验证数值或性能。

本轮成功的 audit 还显式设置已有的 PTO ISA 路径配置，防止 upstream 在变量为空时
把工作目录下的 `include` 误当作外部 kernel 的相对 include。首次失败日志保留。

```bash
export PTO_ISA_ROOT=/data/i-series/i1-auto-runtime/build/pto-isa
PYTHONPATH="$PWD/python" .venv/bin/python \
  /data/i-series/i1-auto-runtime/examples/i1_auto_qwen_calibration/audit_compiler_qwen.py \
  --lib-root "$PWD/build/pypto-lib" \
  --metadata /data/i-series/results/i1-auto-qwen-20261207-card6/compile/qwen-input-metadata.json \
  --output /data/i-series/results/i1-auto-qwen-reproduce-card6/compile/qwen-metadata-audit
```

这会生成新的 specialized/lowered IR、orchestration C++ 与结构证明摘要。
其产物来自 compiler `1a4dad16 + 本轮改动`，不会复用 d643 harvest 的成本或性能。

## 尚未执行的流程

没有可执行的“已验证 Route B/Route A hint-on”复现命令，因为本轮未完成这些阶段。
不把临时统计表注入调度器，不把诊断图当作编译器静态证明，也不伪造配对/ bootstrap。
如果后续获准重启，应先补齐结构证明和成本 guard，再冻结同源产物、模型与参数，
另开 paired cohort，保持一 case 一进程，诊断与性能分离。
