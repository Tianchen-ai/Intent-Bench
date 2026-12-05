# IntentDSL Bench Agent 入口

提交先在临时 `staging` 与受影响下游一起通过 CI，再快进发布到 main。硬件测试使用候选依赖的确切 SHA；失败时保留 staging 供排查。

首次进入本仓时，先用联表查询命令确认产品出口、workload 源码位置、适用设备、同设备参照与就地复现命令（登记期零编译、不导入设备 SDK）：

```sh
compilerinfra-dev --workspace ../compilerinfra/projects/intentdsl layout
compilerinfra-dev --workspace ../compilerinfra/projects/intentdsl doctor
compilerinfra-dev --workspace ../compilerinfra/projects/intentdsl bench-list '{"exit": "triton"}'
compilerinfra-dev --workspace ../compilerinfra/projects/intentdsl bench-describe softmax
```

## 目录职责与单点生长

完整边界说明见 `compilerinfra` 的 [doc/bench.md](https://github.com/Tianchen-ai/compilerinfra/blob/main/doc/bench.md)。严禁新增 `group8` 等按批次或版本号命名的文件，四类扩展各自只改一处：

- **DSL 作者算子**：放在 `Intent` 仓 `examples/<领域>/`（不在核心可导入包内），Bench 通过 `INTENT_ROOT` 或 `--intent-root` 加载。
- **Workload 与数学 oracle**：放在本仓 `src/intent_bench/workloads/<领域>.py`（登记输入构造、FP64/原精度数学 oracle、参测能力 tag 与必要的带理由 `ToleranceOverride`）。
- **参照库 provider**：放在本仓 `src/intent_bench/providers/<库>.py`（`ReferenceProvider` 自动发现，声明 `compiled`/`library`/`eager`；CNNL 与 GGML 通过 `implementations/native_libraries.py` 在同一进程内用 `ctypes` 直接调用，缓存于 `${XDG_CACHE_HOME:-~/.cache}/intent-bench/native/`）。
- **上游参照源码与许可证**：连同各自 `LICENSE` 放在本仓 `src/intent_bench/references/<上游>/`；新增硬件计时适配器放在 `compilerinfra/bench/compilerinfra_bench/devices/<kind>.py`；新增编译出口放在 `Intent/exits/<exit>/`。

## 目标机就地运行与输出

- **就地执行**：在目标机上安装 `compilerinfra`、`Intent` 与 `Intent-Bench`，直接就地运行 `intent-bench`（不做跨机 `scp`/`npy`/Base64 分发；远端机器经外部 SSH 登录后在目标机本地执行）：
  ```sh
  INTENT_ROOT=/path/to/Intent intent-bench run softmax --device cuda:0 --case 64x1024-float16 \
    --impl intent-v2:triton,inductor --baseline inductor
  ```
- **运行输出**：默认根目录为 XDG 路径 `${XDG_STATE_HOME:-~/.local/state}/intent-bench`（可用 `INTENT_BENCH_OUTPUT_ROOT` 覆盖）。每次运行独立写入 `runs/<id>/`，并通过原子替换将 `latest` 软链接指向最新一次运行，不删除历史结果；里程碑计分板 CSV 存于 `results/<ver>/`。
- **提交检查**：不修改编译器算法或放宽容差以迁就测试；启用 `.githooks/pre-push`（`git config core.hooksPath .githooks`），未经授权不执行 `git push`。
- 显式选择 CUDA 设备运行时，控制进程先排队取锁，再启动计时限额内的 worker。`worker.log` 记录取锁耗时、执行阶段和超时调用栈。

## 数值正确

正确指结果落在作者合同允许的范围内，不要求和某个参照逐位相同。浮点输出以同输入的 FP64 结果为准计误差：先按 dtype 默认容差比较；不通过时，编译结果的误差不超过参照实现自身误差的 k 倍也算正确（PyTorch Dynamo `same()`）。整数、索引、布尔和特殊值核对精确值。只有严格档下正确舍入的单步运算、作者声明的求值顺序和检测禁用变换的语义探针才逐位核对。NaN 或 Inf 位置不同、写了不该写的元素，即使误差在容差内也是错误。判据和用法见 [docs/numerics.md](docs/numerics.md) 与 [doc/bench.md](https://github.com/Tianchen-ai/compilerinfra/blob/main/doc/bench.md)。要求更严或更松，同样要给出处或在此判据下失败的用例。
