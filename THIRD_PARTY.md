# Source attribution

IntentDSL Bench's framework and authored adapters are Apache-2.0 licensed, as in
the originating IntentDSL project. Vendored upstream reference implementations
retain their own headers and `LICENSE` files inside each `src/intent_bench/references/<upstream>/`
directory; the framework license does not replace those terms.

| Directory (`src/intent_bench/references/`) | Upstream | License |
|---|---|---|
| `triton/` | [Triton](https://github.com/triton-lang/triton) | MIT (`triton/LICENSE`) |
| `liger-kernel/` | [Liger Kernel](https://github.com/linkedin/Liger-Kernel) | BSD-2-Clause (`liger-kernel/LICENSE`) |
| `tritonbench/` | [Tritonbench](https://github.com/meta-pytorch/tritonbench) | BSD-3-Clause (`tritonbench/LICENSE`) |
| `meta-applied-ai/` | [Applied AI](https://github.com/meta-pytorch/applied-ai) | BSD-3-Clause (`meta-applied-ai/LICENSE`) |
| `state-spaces-mamba/` | [Mamba](https://github.com/state-spaces/mamba) | Apache-2.0 (`state-spaces-mamba/LICENSE`) |
| `vllm/` | [vLLM](https://github.com/vllm-project/vllm) | Apache-2.0 (`vllm/LICENSE`) |
| `cutile-python/` | [cuTile Python](https://github.com/NVIDIA/cutile-python) | Apache-2.0 (`cutile-python/LICENSE`) |
| `tilegym/` | [TileGym](https://github.com/NVIDIA/TileGym) | MIT (`tilegym/LICENSE`) |
| `modular_mojo/` | Authored Mojo & Modular MAX bindings | Apache-2.0 (`modular_mojo/LICENSE`) |
| `triton_weft/` | Authored Triton-Weft CPU / RVV kernels | Apache-2.0 (`triton_weft/LICENSE`) |

Mojo implementations using MAX call an external installed SDK; GGML, oneDNN, CUB,
and CNNL are likewise external libraries, not bundled binaries. Workloads retaining
historical `flaggems_histogram` identifiers use independent PyTorch implementations.
