"""Compare V2 author programs (`Intent/examples/`) against mature provider baselines."""
from __future__ import annotations

from dataclasses import replace

from compilerinfra_bench import attach_device_call, cnrt_timer, sample_timer

from ..model import Case, Implementation, PreparedCall, Workload
from ..providers import provider_implementations
from .author_inputs import (
    MOE_BLOCK_SIZE,
    MOE_EXPERTS,
    MOE_PADDED_ROUTES,
    MUTABLE_INPUT_INDICES,
    PROGRAM_DESCRIPTIONS,
    ProgramInput,
    inputs as author_inputs,
    project_reference_output,
)

PROGRAM_NAMES = tuple(PROGRAM_DESCRIPTIONS)


def _device(env, backend=None):
    from ..exits import resolve_backend_device

    return resolve_backend_device(env, backend)


def _q4_reference(values, env, implementation):
    from ..workloads.weft import q4_projection_reference

    weights_in, activation_in = values["arguments"]
    weights_np = weights_in.to_numpy()
    activation_np = activation_in.to_numpy()
    _device(env, implementation)

    if implementation in {"aten:source", "inductor"}:
        import torch
        from ..providers._common import attach_inductor_warmup, compile_with_inductor
        from ..references.aten_rows import q4_projection
        from ..source_support import functional_launch

        device = _device(env, implementation)
        if device.startswith("mlu"):
            import torch_mlu  # noqa: F401
        if device == "cpu":
            torch.set_num_threads(env.threads)
        args = (torch.as_tensor(weights_np, device=device), torch.as_tensor(activation_np, device=device))
        raw_fn = lambda: q4_projection(*args)
        fn = compile_with_inductor(raw_fn) if implementation == "inductor" else raw_fn
        call = functional_launch(fn)
        call.device = device
        call.owners = args
        call.metadata["library"] = (
            f"PyTorch Inductor Q4_K dot ({device})"
            if implementation == "inductor"
            else "ATen Q4_K dot including Q8_K activation quantization"
        )
        call = attach_device_call(call)
        if implementation == "inductor":
            call = attach_inductor_warmup(call)
    elif implementation == "ggml":
        from ..implementations.native_libraries import ggml

        raw_call = ggml("q4_projection_packed", None, (weights_np, activation_np), env)
        get_output = raw_call.result
        call = replace(raw_call, result=lambda: get_output().reshape(-1))
    elif implementation == "oracle":
        try:
            import torch

            fp64 = torch is not None and torch.empty((), dtype=torch.float32).dtype == torch.float64
        except ImportError:
            fp64 = False
        call = PreparedCall(
            lambda: None,
            lambda fp64=fp64: q4_projection_reference(weights_np, activation_np, fp64=fp64),
            device="cpu",
        )
    else:
        raise NotImplementedError(("q4_projection", implementation))

    call.metadata.update(author_program="q4_projection", input_profile="V2 author program")
    return call


def prepare_program_reference(name, values, env, implementation="torch", *, allow_subnormal_ftz=False):
    if implementation != "oracle" and getattr(env, "device", "").startswith("mlu"):
        from ..mlu_capabilities import check_mlu_reference_capability

        check_mlu_reference_capability(
            "program/" + name,
            implementation=implementation,
            device=env.device,
            env=env,
            inputs=values,
        )
    if implementation == "inductor" and name != "q4_projection":
        import torch
        from ..providers._common import attach_inductor_warmup, compile_with_inductor
        from ..providers.torch_aten import _PROGRAM_ATEN_SOURCE

        _VECTORIZED_INDUCTOR_TORCH = {"paged_decode", "causal_linear_attention", "gated_delta"}
        base_impl = (
            "torch"
            if name in _VECTORIZED_INDUCTOR_TORCH
            else ("aten:source" if name in _PROGRAM_ATEN_SOURCE else "torch")
        )
        if env.device in ("cpu", "auto"):
            torch.set_num_threads(env.threads)
        call = prepare_program_reference(
            name, values, env, base_impl, allow_subnormal_ftz=allow_subnormal_ftz
        )
        holder = getattr(call, "_fn_holder", None)
        if not holder:
            raise NotImplementedError((name, "inductor"))
        orig_fn = holder[0]
        holder[0] = compile_with_inductor(orig_fn)
        call.metadata["library"] = f"PyTorch Inductor ({call.device}, from {base_impl})"
        call = attach_device_call(call)
        return attach_inductor_warmup(call)
    if implementation == "ggml" and name in ("relu", "transpose", "layer_norm", "softmax"):
        from ..implementations.native_libraries import ggml

        args = tuple(arg.to_numpy() if isinstance(arg, ProgramInput) else arg for arg in values["arguments"])
        return ggml(name, None, args, env)
    if name == "q4_projection":
        return _q4_reference(values, env, implementation)

    import torch
    from ..source_support import functional_launch

    device = _device(env, implementation)
    if implementation in {"cnnl", "oracle"} and device.startswith(("mlu:", "npu:")):
        device = "cpu"
    if device.startswith("mlu:"):
        import torch_mlu  # noqa: F401
    dtypes = {
        "f16": torch.float16,
        "f32": torch.float32,
        "bf16": torch.bfloat16,
        "i8": torch.int8,
        "u8": torch.uint8,
        "i32": torch.int32,
        "i64": torch.int64,
        "f8e4m3fn": torch.float8_e4m3fn,
    }

    def to_tensor(value):
        if not isinstance(value, ProgramInput):
            return value
        dt = dtypes[value.dtype]
        if value.dtype == "f8e4m3fn":
            raw = torch.from_numpy(value.data.copy()).reshape(value.shape).to(device)
            return raw.view(dt)
        cpu_t = torch.frombuffer(bytearray(value.data.tobytes()), dtype=dt).reshape(value.shape).clone()
        return cpu_t.to(device)

    arguments = tuple(to_tensor(v) for v in values["arguments"])
    mutable = MUTABLE_INPUT_INDICES.get(name, ())

    def bind_call(call):
        initial = []
        for index in mutable:
            val = arguments[index]
            if val.device.type == "cpu":
                import numpy as np

                contents = val.detach().view(torch.uint8).numpy()
                saved = contents.copy()
                initial.append(lambda contents=contents, saved=saved: np.copyto(contents, saved))
            else:
                saved = val.clone()
                initial.append(lambda val=val, saved=saved: val.copy_(saved))
        if initial:
            call.reset = lambda: [restore() for restore in initial]
        try:
            call.launch()
        except Exception:
            if call.close:
                call.close()
            raise
        return call

    if implementation == "aten:cpu":
        from ..implementations.aten_cpu import prepare

        op_name = "batched_gemm_subnormal_ftz" if name == "batched_gemm" and allow_subnormal_ftz else name
        call = bind_call(prepare(op_name, arguments, env))
    elif implementation == "inductor:cpu":
        from ..implementations.aoti_cpu import prepare

        call = bind_call(prepare(name, arguments, env))
    elif implementation == "vllm:cpu":
        from ..implementations.aten_cpu import prepare

        call = bind_call(
            prepare("vllm_moe_alignment", (*arguments, MOE_EXPERTS, MOE_BLOCK_SIZE, MOE_PADDED_ROUTES), env)
        )
    elif implementation == "ggml":
        from ..implementations.native_libraries import ggml

        if name != "gated_delta":
            raise NotImplementedError((name, implementation))
        *gvals, scale = arguments
        if scale != gvals[0].shape[-1] ** -0.5:
            raise ValueError("GGML gated delta uses inverse-square-root query scaling")
        if any(v.dtype != torch.bfloat16 or not v.is_contiguous() for v in gvals):
            raise ValueError("GGML gated delta binding requires contiguous BF16 inputs")
        bits = tuple(v.view(torch.uint16).numpy() for v in gvals)
        call = bind_call(ggml(name, None, bits, env))
    elif implementation == "cnnl":
        from ..implementations.native_libraries import cnnl

        operation = "matmul" if name == "gemm" else name
        call = bind_call(cnnl(operation, None, tuple(v.numpy() for v in arguments), env))
    elif name == "histogram" and implementation == "aten:source":
        from ..references.aten_rows import histogram

        c = functional_launch(lambda: histogram(arguments[0], 256))
        c.device = device
        c.metadata["library"] = "ATen integer histogram with excluded bin"
        call = bind_call(attach_device_call(c))
    elif name == "histogram":
        from ..implementations.cub import histogram

        call = bind_call(histogram(arguments[0], env))
    elif implementation == "mojo":
        if name == "rope":
            from ..implementations.max_rope import prepare

            call = bind_call(prepare(arguments, env))
        else:
            from types import SimpleNamespace
            from ..references.modular_mojo.modular.normalization.layer_norm.layer_norm_runtime import prepare

            native = prepare(SimpleNamespace(workers=env.threads, executable=env.options.get("mojo")), *arguments)
            metadata = {
                "library": "MAX rowwise LayerNorm moments",
                "reference_source": "references/modular_mojo/modular/normalization/layer_norm/layer_norm.mojo",
            }
            c = PreparedCall(
                native.launch,
                native.result,
                device=device,
                timing="cpu_native_monotonic",
                owners=native,
                metadata=metadata,
                native_measure=lambda settings: sample_timer(native, settings, None, metadata=metadata),
            )
            call = bind_call(c)
    elif name in {"csr_spmv", "ragged_gemm", "int8_gemm", "causal_convolution", "moe_alignment", "nonzero"}:
        from ..references.author_irregular import prepare

        call = bind_call(prepare(name, implementation, arguments, env))
    elif name in {"attention", "paged_decode", "mamba_chunk_state", "gated_delta", "causal_linear_attention", "fp8_gemm"}:
        from ..references.author_streaming import prepare

        call = bind_call(prepare(name, implementation, arguments, env))
    elif name in {"swiglu", "rope", "jagged_mean", "cumsum", "batch_norm", "group_norm_backward", "adamw", "cholesky", "dropout"}:
        from ..references.author_programs import prepare as prepare_additional

        call = bind_call(prepare_additional(name, implementation, arguments, env))
    else:
        x = arguments[0]
        source = "PyTorch ATen " + device.split(":")[0].upper()
        if implementation == "triton":
            from ..source_support import PACKAGE_ROOT as PROJECT_ROOT, load_module

            paths = {
                "softmax": "triton/normalization/softmax/02-fused-softmax_runtime.py",
                "layer_norm": "triton/normalization/layer_norm/05-layer-norm_runtime.py",
                "gemm": "triton/gemm/dense/03-matrix-multiplication_runtime.py",
                "embedding": "liger-kernel/embedding/lookup/embedding_runtime.py",
            }
            path = PROJECT_ROOT / "references" / paths[name]
            runtime = load_module(path, "author_reference_" + name)
            if name == "softmax":
                native = runtime.load_softmax()
                function = lambda: native(x)
            elif name == "gemm":
                native = runtime.load_matmul()
                function = lambda: native(*arguments)
            elif name == "layer_norm":
                native = runtime.load_layer_norm()
                function = lambda: native(x, (x.shape[-1],), arguments[1], arguments[2], arguments[4])
            else:
                function = lambda: runtime.LigerEmbeddingFunction.apply(*arguments)
            source = str(path)
        elif implementation == "cutile":
            from ..implementations.context import Context
            from ..source_support import PACKAGE_ROOT as PROJECT_ROOT, tilegym_source

            context = Context(env.compiler, PROJECT_ROOT, None, "cutile", environment=env)
            path = "activation/relu/relu.py" if name == "relu" else "gemm/batched/bmm.py"
            module = tilegym_source(context, "references/tilegym/" + path, "author_" + name)
            function = (lambda: module.relu(x)) if name == "relu" else (
                lambda: module.bmm(*arguments, transpose_a=False, transpose_b=False, static_persistent=True, compiler_timeout=60)
            )
            source = "NVIDIA TileGym/" + path
        elif implementation in {"oracle", "aten:source"} and name == "layer_norm":
            from ..references.aten_rows import raw_moment_norm

            function = lambda: raw_moment_norm(*arguments)
            source = "ATen FP32 raw moments and rsqrt"
        elif implementation in {"oracle", "aten:source"} and name == "softmax":
            from ..references.aten_rows import softmax

            function = lambda: softmax(x)
            source = "ATen FP32 exp, sum and div"
        elif name == "relu":
            function = lambda: torch.relu(x)
        elif name == "softmax":
            function = lambda: torch.softmax(x, dim=-1)
        elif name == "transpose":
            function = lambda: x.t().contiguous()
        elif name == "embedding":
            function = lambda: torch.nn.functional.embedding(arguments[1], x)
        elif name == "layer_norm":
            function = lambda: torch.nn.functional.layer_norm(
                x, (x.shape[-1],), arguments[1], arguments[2], arguments[4]
            )
        elif name == "gemm":
            function = lambda: torch.mm(x, arguments[1])
        elif name == "batched_gemm":
            if device == "cpu" and not allow_subnormal_ftz:
                function = lambda: torch.bmm(x.float(), arguments[1].float()).to(torch.bfloat16)
            else:
                function = lambda: torch.bmm(x, arguments[1])
        else:
            raise NotImplementedError(name)

        c = functional_launch(function)
        c.device = device
        c.owners = arguments
        if device == "cpu" and implementation in {"torch", "aten:source"}:
            c = attach_device_call(c)
        if device.startswith("mlu:"):
            stream = torch.mlu.current_stream(device)
            if name == "batched_gemm" and implementation == "torch" and "370" in torch.mlu.get_device_name(x.device.index):
                c.metadata["numerical_contract"] = "allow_subnormal_ftz"
                c.metadata["scope_note"] = (
                    "Native MLU370 BF16 bmm flushes subnormal inputs and products. "
                    "This matches the author-unspecified BF16 dot and explicit FTZ. "
                    "Explicit IEEE or FP32-product is a separate contract."
                )
            c.native_measure = lambda settings: cnrt_timer(c.launch, stream, settings)
            c.synchronize = stream.synchronize
            c.timing = "cnrt_notifier"
        c.metadata["library"] = source
        call = bind_call(c)

    if device.startswith("mlu:") and implementation in {"torch", "aten:source"} and not call.native_measure:
        stream = torch.mlu.current_stream(device)
        call.synchronize = stream.synchronize
        call.native_measure = lambda settings: cnrt_timer(call.launch, stream, settings, call.reset)
        call.timing = "cnrt_notifier"
    if implementation in {"torch", "aten:source"} and device == "cpu":
        attach_device_call(call)
    call.metadata.update(author_program=name, input_profile="V2 author program")
    raw_result = call.result
    wrapped = replace(call, result=lambda: project_reference_output(name, raw_result(), arguments))
    if hasattr(call, "_fn_holder"):
        wrapped._fn_holder = call._fn_holder
    return wrapped


def register(suite):
    import inspect
    from ..implementations.v2_program import registrations as v2_registrations

    src_file = inspect.getsourcefile(register) or __file__
    lines = open(src_file, encoding="utf-8").read().splitlines()
    line_map = {}
    for idx, text in enumerate(lines, 1):
        for key in PROGRAM_NAMES:
            if f'"{key}"' in text and key not in line_map:
                line_map[key] = idx

    for name in PROGRAM_NAMES:
        wname = "program/" + name
        extra_meta = {
            "description": PROGRAM_DESCRIPTIONS[name],
        }
        if name != "batched_gemm":
            extra_meta["case"] = "author"
        oracle_id = (
            "intent_bench.workloads.programs:histogram_oracle"
            if name == "histogram"
            else f"intent_bench.workloads.programs:prepare_program_reference({name}, oracle)"
        )
        suite.register(
            name=wname,
            family="program",
            factory="intent_bench.workloads.programs:build",
            argument=name,
            tags=(wname,),
            implementations=[*v2_registrations(name)],
            oracle=oracle_id,
            source_file=src_file,
            source_line=line_map.get(name, 1),
            extra_metadata=extra_meta,
        )


def build(name):
    if name not in PROGRAM_NAMES:
        raise KeyError(name)
    wname = "program/" + name
    implementations = provider_implementations(wname)
    from ..implementations.v2_program import registrations

    implementations.update(registrations(name))

    def histogram_oracle(case, values):
        import numpy as np
        import torch

        samples = values["arguments"][0].to_numpy()
        indices = samples.astype(np.int32)
        counts = np.bincount(indices[(indices >= 0) & (indices < 256)], minlength=256).astype(np.int32)
        return torch.from_numpy(counts)

    oracle = (
        histogram_oracle
        if name == "histogram"
        else Implementation(
            "oracle",
            lambda case, values, env: prepare_program_reference(
                name,
                values,
                env,
                "oracle",
                allow_subnormal_ftz=bool(case.parameters.get("allow_subnormal_ftz")),
            ),
        )
    )
    canonicalize = None
    if name == "nonzero":
        canonicalize = lambda out: (out["indices"], out["counts"]) if isinstance(out, dict) else out
    elif name == "moe_alignment":

        def canonicalize(out):
            import torch

            if isinstance(out, dict):
                if out["block_size"] != MOE_BLOCK_SIZE:
                    raise AssertionError("MoE alignment block size differs")
                items = (out["route_ids"], out["expert_blocks"], out["total_padded"])
            else:
                items = out
            sorted_ids, expert_ids, total = (
                v.detach().cpu() if isinstance(v, torch.Tensor) else torch.as_tensor(v)
                for v in items
            )
            total_value = int(total.reshape(-1)[0].item())
            blocks = total_value // MOE_BLOCK_SIZE
            canonical_ids = sorted_ids[:total_value].clone()
            active_experts = expert_ids[:blocks]
            for expert in range(MOE_EXPERTS):
                expert_blocks = torch.nonzero(active_experts == expert).flatten()
                if expert_blocks.numel() == 0:
                    continue
                begin = int(expert_blocks[0].item()) * MOE_BLOCK_SIZE
                end = (int(expert_blocks[-1].item()) + 1) * MOE_BLOCK_SIZE
                canonical_ids[begin:end] = torch.sort(canonical_ids[begin:end]).values
            return (canonical_ids, active_experts, total)

    cases = (
        [Case("author"), Case("subnormal_ftz", {"allow_subnormal_ftz": True})]
        if name == "batched_gemm"
        else [Case("author")]
    )
    return Workload(
        "program/" + name,
        cases,
        lambda case, seed: author_inputs(name, seed),
        implementations,
        oracle=oracle,
        canonicalize=canonicalize,
        family="program",
        parameter_keys=(),
    )
