# IntentDSL Bench

<!-- SCOREBOARD-INLINE:START -->The five-exit same-semantics scoreboard covers **789** full calls (**764** matched on the same device: **419 faster, 187 tied, 158 slower**, plus **25** without a same-semantics device reference, benchmarked against the fastest mature same-device implementation). [Measurements and hardware](https://github.com/Tianchen-ai/Intent/blob/main/doc/scoreboard.en.md)<!-- SCOREBOARD-INLINE:END -->

Independent operator correctness and performance comparisons. [中文](README.md) · [Attribution](THIRD_PARTY.md)

Intent owns local JIT, target discovery, compilation, ABI binding and execution.
Bench runs **in-place** on the target machine, owning inputs, implementations (including in-process `ctypes` native bindings), oracles and measurement.
Author programs live in the `Intent` repository under `examples/<domain>/` (loaded via `INTENT_ROOT` or `--intent-root`).

## In-place installation and execution

`intentdsl-bench`, `compilerinfra-bench`, and `intentdsl` are published on PyPI. All compilation, numerical verification, and timing execute locally on the target machine (cross-machine `scp`/`npy`/Base64 `WorkerSession` dispatch has been removed). Author programs are loaded from an `Intent` checkout under `examples/<domain>/` via `INTENT_ROOT`.

### GPU / CPU hosts

Install the prebuilt packages directly via `pip` on the target machine and point `INTENT_ROOT` at an `Intent` checkout:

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

When developing `Intent-Bench` locally, run `python -m pip install -e .` for an editable install.

Add `--variants` to a run to probe the selected cases along their declared batch, feature and reduction axes, batch ranks and floating types. The default command runs the original cases. Use `describe` to inspect the declarations or `--case 'primary~variant'` to reproduce one row. Inputs, oracle and numerical checks come from the same workload.

Select both participants with `--impl` and name the reference with `--baseline`. The terminal, HTML report and `variants.csv` show primary and variant speedups. Relative scaling divides the reference's latency change by the implementation's latency change. Values below 0.5 indicate a drop of more than half in relative performance. Absolute speedups require matching timing methods. Inputs rejected by the author's signature appear as `unsupported`.

### MLU370 hosts

MLU370 hosts (glibc ≥2.28) install the exact same `intentdsl` `manylinux_2_28_x86_64` wheel without an LLVM/MLIR SDK; with Cambricon NeuWare (`/usr/local/neuware`) and `torch_mlu` installed on the host, install via `pip` and run in-place:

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

### SG2044 / riscv64 hosts

On SG2044 (`riscv64`, glibc ≥2.38, Python 3.10–3.11), upgrade `pip` to `>=24.2` first so `pip` matches `manylinux_2_38_riscv64`, then install `"intentdsl[cpu]"` and `intentdsl-bench` directly from PyPI:

```sh
python -m pip install -U "pip>=24.2"
python -m pip install "intentdsl[cpu]" intentdsl-bench
intentdsl doctor --backend weft
```

The output root defaults to the XDG state path (`${XDG_STATE_HOME:-~/.local/state}/intent-bench`) and can be overridden via `INTENT_BENCH_OUTPUT_ROOT`, `--output-root` or `output_root` in `~/.config/intent-bench/config.json`. Implementations
are explicit. A baseline must be selected and is independent of the numerical oracle.
Both Intent GPU backends can share one native baseline. Torch and framework wrappers
are used only when selected.

list/describe query declarations without compilation or device startup. run performs
numerical checks and timing. check uses the installed author programs at source/native/run
stages; executed alone is not numerical validation. experiment selects an explicit paper
or Agent protocol. compare/report read existing results.

## Judging numerical differences

When compiled outputs differ from a reference implementation, follow three steps (full specification in [docs/numerics.md](docs/numerics.md)):

1. **Check active permissions in `inspect`**: inspect the product's effective numerical permissions and deviations (via `compilerinfra-dev` `inspect readiness` or `metadata.numerical_verdict.permissions` in `results.json`).
2. **Run Bench's numerical verdict**: run `intent-bench run <workload> --env <env> --impl <impl> --check-only` to evaluate hard checks (exact integers/indices, NaN/Inf positions and signs, sentinel guards), RMS-scaled `assert_close`, and Dynamo `same()` k-factor RMSE / 10x max-error bounds relative to FP64.
3. **Classify by verdict**: differences within the verdict are permitted under the contract; differences outside the verdict (or any hard-check failure) are bug candidates—follow `first_failure` and `next_action` in `metadata.numerical_verdict`.

## Execution, device locks and output

Copy a template from `examples/environments/{gpu,cpu,mlu}.json` to `~/.config/intent-bench/environments/` or pass its path directly to `--env`.

Profiles select local Python, device, threads and toolchain paths on the target machine (connect via SSH externally when working on a remote machine, then run `intent-bench` in-place). Native library bindings (`cnnl`, `ggml`) load shared libraries in-process via `ctypes` (cached under `${XDG_CACHE_HOME:-~/.cache}/intent-bench/native/`) without `.npy` or Base64 subprocess serialization.
CPU `cpus` selects the allowed core set; `threads` is a budget; Intent discovers ISA/VLEN locally.
MLU uses `device="mlu:0"` and NeuWare paths in `options`.

CLI, Python API, MCP and suites share `RunRequest` and the local execution service. Requests have timeouts and preserve failure stages/logs. The `compilerinfra-bench` device layer automatically acquires canonical locks at `/tmp/compilerinfra-<device>.lock` (`/tmp/compilerinfra-cpu.lock`, `/tmp/compilerinfra-cuda-0.lock`, `/tmp/compilerinfra-mlu-0.lock`, etc.) during device windows to serialize concurrent invocations on the same hardware.

Use `--oracle-env` when the active interpreter lacks an oracle's optional dependencies and another local Python environment on the machine provides them.

```text
${XDG_STATE_HOME:-~/.local/state}/intent-bench/
  runs/<YYYYMMDD-HHMMSS-env-workload-id>/
  latest -> runs/<newest-run-id>
  experiments/<experiment>/<run>/
  build/
  work/

${XDG_CACHE_HOME:-~/.cache}/intent-bench/
  <environment>/
  native/
```

Each default invocation writes to a fresh `runs/<id>/` directory and atomically updates the `latest` symlink without deleting previous runs. Shared compile caches remain separate, and temporary worker staging is cleaned up after completion.

## Measurement

Default scope=operator measures prepared computation. CUDA replays the complete operator
with timing events inside the graph. Input restoration, L2 eviction and Python submission
are outside. Every required kernel and state update remains inside. Cache eviction uses
at least 256 MiB or a larger-than-L2 allocation; cache=warm is explicit. Capture failure
does not silently change methods; timing=cuda_event is an explicit alternative.

CPU native calls bind and allocate first, then time all kernels in one native C ABI interval.
The sequence timer needs CXX or c++. MLU measures the complete queue using CNRT notifiers.
Pure Python/eager CPU implementations are accurately labeled host timing.
Only scope=host_call enables optional Python/framework wrappers.

Compilation, initial invocation/tuning and warm measurements are separate. Default budgets
are 25 ms warmup and 100 ms sampling; samples/warmup override counts. JSON retains raw
milliseconds and diagnostics; CSV/HTML are summaries. Speedup is baseline_ms/implementation_ms
only for numerically valid, matching devices, scopes, boundaries and cache policies.
With three or more samples on each side, the comparison spans candidate Q1 / baseline Q3 through candidate Q3 / baseline Q1. An interval wholly below 0.95 or above 1.05 counts as faster or slower. JSON and CSV retain the interval and the interquartile range. For repeated measurements, `compilerinfra_bench.compare_latency` takes matched rounds and requires agreement across all rounds.

## Python and custom implementations

```python
from intent_bench import RunRequest, run, load_environment
outcome = run(RunRequest(
    "softmax", ("intent-v2:triton", "triton"),
    environment=load_environment("examples/environments/gpu.json"),
    cases=("64x1024-float16",), baseline="triton",
))
```

A user file exports Workload. Implementation.prepare returns PreparedCall with launch,
result and optional reset, compile, synchronize, close and native_measure. Prepare binds
and allocates; compile builds; launch includes all required kernels. See
[mutable CPU](examples/custom.py) and [GPU composition](examples/custom_softmax.py) examples.
Run the Python callable example with `intent-bench run examples/custom.py:bench --impl mine --scope host_call`.

When extending the suite, run the `compilerinfra-dev` entry path to inspect registered units, available devices, same-device references and ready-to-run `reproduce` commands, and follow the single-point growth rules (full specification in [compilerinfra doc/bench.md](https://github.com/Tianchen-ai/compilerinfra/blob/main/doc/bench.md); numerical verdict entry above and in [docs/numerics.md](docs/numerics.md)):

```sh
compilerinfra-dev --workspace ../compilerinfra/projects/intentdsl layout
compilerinfra-dev --workspace ../compilerinfra/projects/intentdsl doctor
compilerinfra-dev --workspace ../compilerinfra/projects/intentdsl bench-list '{"exit": "triton"}'
compilerinfra-dev --workspace ../compilerinfra/projects/intentdsl bench-describe softmax
```

- **New exit**: edit only `exits/<exit>/` in the product repository (declaring `device_kind`).
- **New device**: edit only `compilerinfra/bench/compilerinfra_bench/devices/<kind>.py` in the skeleton.
- **New reference implementation**: register a `ReferenceProvider` in `src/intent_bench/providers/<lib>.py`, and place licensed upstream reference sources with their `LICENSE` under `src/intent_bench/references/<upstream>/`.
- **New workload**: place the author program under `examples/<domain>/` in the product repository, and edit only `src/intent_bench/workloads/<domain>.py` in this repository (no batch-named files such as `group8`).

## Experiments and plugins

experiment paper --protocol protocol.json consumes a name and complete RunRequest records
in requests. Each declares method, scope, cache, samples and warmup; daily defaults do not
rewrite the protocol. Results go to experiments; historical paper tables remain intact.
experiment agent generate and evaluate remain separate; first submissions are never revised
using test feedback. Agent outputs belong under output/experiments.

intent-bench plugin --output /path/to/output/build/plugin exports the installed plugin.
Its manual/compiler MCP servers start the Intent package directly. Bench MCP submits the
same requests as CLI/API and exposes background status. See [plugin installation](docs/codex-plugin.md).
