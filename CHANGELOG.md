# Changelog

## Unreleased

- Drop device locks and the `skipped_busy` status; a worker's timeout now covers only its own work. CI keeps only the x86 tests that need Torch and GGML; the per-device sample runs are gone.

## 0.3.0

### Unified Benchmark Architecture
- Organize the suite by operator domain (`workloads/<domain>.py`), reference library providers (`providers/<lib>.py`), in-process native bindings (`native/<lib>/`), and licensed upstream baselines (`references/<upstream>/` with preserved attributions in `THIRD_PARTY.md`).
- Load IntentDSL author operators directly from an `Intent` checkout (`INTENT_ROOT` / `examples/<domain>/`) and build on `compilerinfra-bench==0.6.0`'s single-file extension interfaces for exits, workloads, devices, and reference providers.

### Direct `pip install`
- Publish `intentdsl-bench` (`0.3.0`, `py3-none-any`) on PyPI with `intent-bench` and `intent-bench-mcp` entry points (`+git<sha>` local versions used only in source checkouts).

### In-Place Target Execution & XDG Output Layout
- Execute compilation, numerical verification, and synchronized hardware timing directly in-process on each target host (GPU, x86 CPU, MLU370, SG2044 RISC-V); cross-machine `scp`/`.npy`/Base64 `WorkerSession` dispatch has been removed.
- Load native C/C++/BANG C/GGML reference libraries in-process via `ctypes`, acquire `/tmp/compilerinfra-<device>.lock` automatically in the device layer, and write each run to `${XDG_STATE_HOME:-~/.local/state}/intent-bench/runs/<id>/` with an atomic `latest` symlink.

### Numerical Verdicts & Strongest-Baseline Scoreboard
- Verify every candidate and reference output against same-input FP64 execution (exact integer/index checks, NaN/Inf position and sign checks, sentinel bounds guards, dtype tolerances, and PyTorch Dynamo `same()` relative error bounds; see [`docs/numerics.md`](docs/numerics.md)).
- Classify faster/tied/slower across three interleaved rounds against the **fastest mature implementation on the same device** (including TorchInductor, vendor libraries, and eager ops), reporting interquartile spread alongside median latency and `bench-describe` reproduction commands.
