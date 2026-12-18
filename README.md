# IntentDSL Bench

<!-- SCOREBOARD-INLINE:START -->当前五出口同语义计分板覆盖 **791** 个完整调用（**766** 项同机同语义配对：**452 快、164 平、150 慢**，另有 **25** 项无同语义设备参照，主对照取同设备最快成熟实现）。[逐项计时与设备](https://github.com/Tianchen-ai/Intent/blob/main/doc/scoreboard.md)<!-- SCOREBOARD-INLINE:END -->

独立的算子正确性检查与性能比较工具。[English](README.en.md) · [第三方来源](THIRD_PARTY.md)

Intent 负责本机 JIT、目标探测、编译、ABI 绑定与执行；Bench 在目标机**就地**选择输入、实现（含同进程 `ctypes` 原生库绑定）、数值对照与测量。作者算子位于 `Intent` 仓库 `examples/<领域>/` 下（通过 `INTENT_ROOT` 或 `--intent-root` 读取），没有 Bench 时也能独立使用。

## 目标机就地安装与运行

`intentdsl-bench` 与底层评测骨架包 `compilerinfra-bench`、`intentdsl` 均已发布至 PyPI，全部编译、验数与计时都在目标机本地进程完成（不再通过跨机 `scp`/`npy`/Base64 分发）。作者算子从 `Intent` 源码仓 `examples/<领域>/` 加载（设置 `INTENT_ROOT`）。

### GPU / CPU 目标机

在目标机上直接通过 `pip` 安装预编译包，并指向克隆好的 `Intent` 仓库：

```sh
python -m pip install "intentdsl[cuda,cpu]" intentdsl-bench
git clone https://github.com/Tianchen-ai/Intent.git
git clone https://github.com/Tianchen-ai/Intent-Bench.git
cd Intent-Bench
export INTENT_ROOT="$PWD/../Intent"
intent-bench describe softmax
intent-bench run softmax --env examples/environments/gpu.json --case 64x1024-float16 --impl intent-v2:triton,triton --baseline triton --check-only
intent-bench run softmax --env examples/environments/gpu.json --case 64x1024-float16 --impl intent-v2:triton,triton --baseline triton
```

本地开发修改本仓时，可执行 `python -m pip install -e .` 覆盖为可编辑安装。

`run --variants` 同时运行所选主 case 和它的形状、batch 秩及浮点类型变体。省略此选项时沿用原有 case。可用 `--case '主case~变体名'` 单独复现一行。每个 workload 在 `workloads/semantics.py` 声明各轴的角色、分组单位和供探测的 dtype，`describe` 可查看。输入、oracle 和计时口径沿用该 workload 的定义。

用 `--impl` 同时选择出口和参照，`--baseline` 指定参照。终端、HTML 和 `variants.csv` 显示主 case 与变体各自的加速比；相对伸缩率是参照延迟变化倍数除以出口延迟变化倍数，低于 0.5 表示相对性能损失过半。绝对加速比要求计时方法一致。作者签名拒绝的输入单列为 `unsupported`。

### MLU370 目标机

MLU370（glibc ≥2.28）复用同一个 `intentdsl` `manylinux_2_28_x86_64` wheel，无需安装 LLVM/MLIR SDK；在已装好 Cambricon NeuWare（默认 `/usr/local/neuware`）与 `torch_mlu` 的环境中直接 `pip` 安装并就地运行：

```sh
python -m pip install intentdsl intentdsl-bench
export NEUWARE_HOME="${NEUWARE_HOME:-/usr/local/neuware}"
export INTENT_ROOT="$PWD/../Intent"
intent-bench run softmax \
  --env examples/environments/mlu.json \
  --case 64x1024-float16 \
  --impl intent-v2:bangc,cnnl \
  --baseline cnnl \
  --option '{"compilerinfra":{"semantic_tier":"approximate_div"}}'
```

### SG2044 / riscv64 目标机

SG2044（glibc ≥2.38，Python 3.10–3.11）升级 `pip>=24.2` 后可直接从 PyPI 安装原生 `manylinux_2_38_riscv64` 的 `"intentdsl[cpu]"` 与 `intentdsl-bench`：

```sh
python -m pip install -U "pip>=24.2"
python -m pip install "intentdsl[cpu]" intentdsl-bench
intentdsl doctor --backend weft
```

需要评测源码版本时，在目标机自己的工作目录检出 `compilerinfra`、`triton-weft`、`Intent` 和 `Intent-Bench`，记下各仓的提交。使用能导入同机参照库的 Python 创建虚拟环境。以下命令从四个源码目录的父目录执行，假定 CMake 能找到 Intent 使用的 LLVM/MLIR SDK。

```sh
python3 -m venv --system-site-packages .venv
. .venv/bin/activate
cmake -S compilerinfra -B sdk-build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCOMPILERINFRA_LINK_MLIR_DYLIB=OFF -DCMAKE_INSTALL_LIBDIR=lib \
  -DCMAKE_INSTALL_PREFIX="$PWD/sdk"
cmake --build sdk-build --parallel 4
cmake --install sdk-build
export CMAKE_PREFIX_PATH="$PWD/sdk${CMAKE_PREFIX_PATH:+:$CMAKE_PREFIX_PATH}"
export WEFT_SHA="$(git -C triton-weft rev-parse HEAD)" CI_ROOT="$PWD/.build-cache"
bash Intent/.github/scripts/install-weft.sh "$PWD/triton-weft"
python -m pip install ./compilerinfra/python ./compilerinfra/bench
python -m pip install ./Intent ./Intent-Bench
export INTENT_ROOT="$PWD/Intent"
intent-bench describe softmax
intent-bench run softmax --env Intent-Bench/examples/environments/cpu.json \
  --case 64x1024-float32 --impl intent-v2:weft,torch --baseline torch
```

构建 weft-core 时可用 `LLVM_SYSPATH` 指定其原生 LLVM SDK。如果已有与 `WEFT_SHA`、本机架构和 Python ABI 匹配的原生 wheel，可直接用虚拟环境的 `python -m pip install /path/to/weft_core-…whl` 安装。用 `describe` 核对所测 case 与参照名称，再从本次运行的 `results.json` 读取双方的数值状态、热执行中位数和干扰告警。

输出根目录默认遵循 XDG 规范（`${XDG_STATE_HOME:-~/.local/state}/intent-bench`），也可通过 `INTENT_BENCH_OUTPUT_ROOT`、`--output-root` 或 `~/.config/intent-bench/config.json` 中的 `{"output_root":"/absolute/path"}` 覆盖。
`--impl` 必填，baseline 必须是本次显式选择的实现之一；它与数值 oracle 独立。
同一原生 baseline 可以与多个 Intent 后端比较。Torch 只是按需选择的独立实现，
普通调用不会自动加上它或额外框架包装。

| 入口 | 用途 |
|---|---|
| list / describe | 查询 workload、实现、case、环境及来源；不编译、不启动设备 |
| run | 正确性与完整算子计时 |
| check | 安装包中的作者 program，分别检查 source/native/run |
| experiment paper / agent | 显式论文协议、Agent 生成或已有候选评测 |
| compare / report | 读取和展示已有结果 |

`check` 的 executed 只表示执行完成；数值对照使用 run。
既有 workload 标识、输入形状和 dtype 保留，数值判据统一由 `compilerinfra-bench` 执行（详见 [数值正确性判据](docs/numerics.md)）；FlagGems 历史名称不表示活跃的
FlagGems baseline。使用 describe 查询当前可选实现。

## 结果和参照不同时怎么判断

编译结果与某个参照实现不逐位一致时，按以下三步判断（完整规格见 [docs/numerics.md](docs/numerics.md)）：

1. **先看 `inspect` 里生效的许可**：通过产品的 `inspect`（如 `compilerinfra-dev` 的 `inspect readiness`）或运行结果 `results.json` 中的 `metadata.numerical_verdict.permissions`，确认本次编译已解析 IR 的生效数值许可（`fastmath`、`denormal_mode`、`ir_permissions`）及相对下游默认的偏离与出处。
2. **再跑 Bench 的数值判据**：执行 `intent-bench run <workload> --env <env> --impl <impl> --check-only`，查看 `metadata.numerical_verdict` 报告的判据分支（硬检查 + RMS 缩放 `assert_close` + Dynamo `same()` k 倍 RMSE 与 10 倍最大误差守卫）、编译结果与参照各自相对 FP64 的误差及比值。
3. **按判据结论分流**：落在判据允许范围内的差异属于浮点归约顺序或已授权许可下的合法差异；超出判据（或触发 NaN/Inf 错位、整数/索引不等、越界/掩码外写入等硬检查失败）才是 bug 候选，按报告中的 `first_failure` 三值与 `next_action` 排查许可、归约精度或编译器变换。

## 执行环境

环境配置位于 `~/.config/intent-bench/environments/NAME.json`，也可直接向 `--env` 传配置路径（模板见 `examples/environments/{gpu,cpu,mlu}.json`）。同一份 `RunRequest` 被 CLI、Python API、MCP 和 suite 共享：

```json
{
  "transport": "local",
  "device": "mlu:0",
  "options": {"neuware": "/usr/local/neuware"}
}
```

评测一律在目标机就地安装并运行（跨机操作时由使用者或 agent 通过外部 SSH 登录目标机后调用本机 `intent-bench`）。CNNL 与 GGML 等原生库在同一进程内经 `ctypes` 直接绑定共享库（缓存于 `${XDG_CACHE_HOME:-~/.cache}/intent-bench/native/`），不经过临时 `.npy` 或 Base64 进程间序列化。
CPU 的 `cpus` 选择允许的执行核集合，`threads` 是线程预算，ISA/VLEN 由产品本机探测。
MLU 使用 `device: "mlu:0"`，Intent 后端选项按原样放在 `options.intent.<backend>`（如 `{"intent":{"mojo":{"compiler":"/path/to/mojo"}}}` 或 `{"intent":{"bangc":{"neuware":"/usr/local/neuware"}}}`）。新增后端不需要修改 Bench 的工具链映射。
`options.triton_ptxas` 和 `options.triton_ptxas_blackwell` 分别传给本机 `TRITON_PTXAS_PATH` 与 `TRITON_PTXAS_BLACKWELL_PATH`。
缺少设备计时适配器时明确报错，不以 Python 提交时间冒充算子时间。

若当前解释器缺少某个数值 oracle 的可选依赖，可通过 `--oracle-env` 指定本机另一个 Python 环境执行原 oracle 与检查器。

超时按请求边界处理；失败保留阶段和日志，不自动换后端或计时方式。
计时不对设备加锁；同机有其他负载时，由设备占用和样本离散度告警标出受干扰的结果。

## 运行输出

```text
${XDG_STATE_HOME:-~/.local/state}/intent-bench/
  runs/<YYYYMMDD-HHMMSS-env-workload-id>/
  latest -> runs/<最新运行目录>
  experiments/<experiment>/<run>/
  build/
  work/

${XDG_CACHE_HOME:-~/.cache}/intent-bench/
  <environment>/
  native/
```

每次默认运行写入独立的 `runs/<id>/` 目录，并通过原子替换将 `latest` 软链接指向最新一次运行，保留全部历史运行记录而不覆盖删除旧结果。编译产物与共享缓存独立保留；worker 临时目录由执行服务回收。

## 测量合同

- 默认 scope=operator。GPU 使用完整算子的图重放，timing events 在图内，
  全部 kernel 和算法必需的状态更新都在区间内；输入恢复、L2 清理与 Python 提交在外。
- CUDA 默认清理至少 256 MiB，或大于设备 L2 的缓存；cache=warm 显式选择热缓存。
  图捕获失败会报错，可显式选择 timing=cuda_event。
- CPU 原生实现提前分配和绑定，多 kernel 在一个 C ABI 原生计时间隔内执行。
  计时器使用 CXX 或 c++ 构建。MLU 使用完整队列的 CNRT notifier 区间。
- host_call 仅在显式选择时构造和测量 Python/框架入口。普通结果不包含额外包装成绩。
- 编译、首次调用/调优、热调用分别记录。默认按 25 ms 预热和 100 ms 采样预算估计次数，
  samples/warmup 可显式覆盖。原始毫秒样本保存在 JSON；CSV/HTML 是简表。
- speedup=baseline_ms/implementation_ms，只比较设备、scope、计时边界和缓存策略匹配且
  数值通过的结果。每侧至少有 3 个样本时，用候选与参照的中间 50% 样本计算倍率范围 `[Q1候选/Q3参照, Q3候选/Q1参照]`。整个范围低于 0.95 或高于 1.05 才判快或慢，其余判平。JSON 和 CSV 保存范围与四分位距（IQR）。多轮同口径采样可传给 `compilerinfra_bench.compare_latency`，各轮方向一致且超出阈值才判快慢。
- 纯 Python 或 eager CPU 实现如实报告 host 时间，不能冒充原生 CPU timer。

## Python API 与扩展

```python
from intent_bench import RunRequest, run, load_environment

outcome = run(RunRequest(
    "softmax", ("intent-v2:triton", "triton"),
    environment=load_environment("examples/environments/gpu.json"),
    cases=("64x1024-float16",), baseline="triton",
))
```

自定义文件暴露 Workload，参见 [可变状态示例](examples/custom.py) 和
[GPU 多 kernel 示例](examples/custom_softmax.py)。
`Implementation.prepare` 返回 PreparedCall：launch、result，以及按需的
reset、compile、synchronize、close、native_measure。
参数绑定和输出分配在 prepare；编译在 compile；所有必需 kernel 在 launch。
设备 SDK 由被选择的实现延迟导入。

向套件扩展正式组件时，先通过 `compilerinfra-dev` 走一遍入口查询（定位真实单元、可用设备、同设备参照与 `reproduce` 复现命令），并遵守单点生长规则（完整说明见 `compilerinfra` 的 [doc/bench.md](https://github.com/Tianchen-ai/compilerinfra/blob/main/doc/bench.md)，数值判据入口见上文与 [docs/numerics.md](docs/numerics.md)）：

```sh
compilerinfra-dev --workspace ../compilerinfra/projects/intentdsl layout
compilerinfra-dev --workspace ../compilerinfra/projects/intentdsl doctor
compilerinfra-dev --workspace ../compilerinfra/projects/intentdsl bench-list '{"exit": "triton"}'
compilerinfra-dev --workspace ../compilerinfra/projects/intentdsl bench-describe softmax
```

- **新增出口**：只改产品仓 `exits/<exit>/`（声明 `device_kind`）。
- **新增设备**：只改骨架 `compilerinfra/bench/compilerinfra_bench/devices/<kind>.py`。
- **新增参照实现**：`ReferenceProvider` 登记在本仓 `src/intent_bench/providers/<lib>.py`，带许可证的上游参照源码归入 `src/intent_bench/references/<upstream>/`（含 `LICENSE`）。
- **新增 workload**：作者程序放入产品仓 `examples/<domain>/`，Bench 侧只改本仓 `src/intent_bench/workloads/<domain>.py`（禁止新增 `group8` 等批次命名文件）。

对比已有结果使用 `compare`，重建报告使用 `report`。

## 实验与插件

`experiment paper --protocol protocol.json` 读取完整 RunRequest 列表
（顶层 name 和 requests）；每条必须显式给出 method、scope、cache、samples、warmup，
不继承日常默认协议，输出写入 experiments。原始论文表和 archive 保持不变。
Agent 的 generate/evaluate 分离；首次交付与不反馈测试结果给生成过程的规则不变：

实验命令的参数和输入格式可通过 `intent-bench experiment --help` 查询。

插件的 Intent 手册和编译 MCP 直接启动 Intent 包的入口；Bench 不生成手册副本。
Bench MCP 的 run_benchmark/check_mainline 提交同一请求服务，run_status 查询后台结果。
[插件安装](docs/codex-plugin.md) · [来源与许可证](THIRD_PARTY.md)
