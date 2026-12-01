from __future__ import annotations

import ast
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
import statistics

import intent
from intent.runtime.artifact import CompiledArtifact
from intent.runtime.diagnostics import NativeObservation
from intent.runtime.source import materialize_python_source
from intent.runtime.triton.program import TuningHooks
from intent.targets import CuTileTarget, TritonTarget
import triton
from triton.compiler.errors import CompileTimeAssertionFailure
from triton.runtime.autotuner import Autotuner
from triton.runtime.errors import OutOfResources, PTXASError
from triton.runtime.jit import JITFunction
from torch.utils._python_dispatch import _disable_current_modes

from compilerinfra_bench import measure_call as measure
from intent_bench.model import Measurement, PreparedCall
from intent_bench.source_support import load_module
from intent_bench.source_support import CUTILE_TUNING_LAUNCH_TIMEOUT_SECONDS


class _ProgramCall:
    def __init__(self, context, name: str, call):
        self.context, self.name, self.call = context, name, call

    def compile(self):
        try:
            self.call.compile()
        finally:
            observed = self.call.observation
            if observed is not None:
                self.context.compilation_observations.append((self.name, observed))

    def launch(self):
        if self.context.compiling:
            self.compile()
        else:
            self.call.launch()

    __call__ = launch

    def __getattr__(self, name):
        return getattr(self.call, name)


class _ProgramRuntime:
    """Intercept this submission's calls through the public prepared-call API."""

    def __init__(self, context, name: str, runtime):
        self.context, self.name, self.runtime = context, name, runtime

    def prepare_call(self, arguments: tuple, *, outputs: tuple | None = None):
        return _ProgramCall(self.context, self.name,
                            self.runtime.prepare_call(arguments, outputs=outputs))

    def run(self, *arguments):
        if not self.context.compiling:
            return self.runtime.run(*arguments)
        call = self.prepare_call(arguments)
        call.compile()
        return call.result()

    def launch(self, *arguments):
        if not self.context.compiling:
            return self.runtime.launch(*arguments)
        interface = self.runtime.interface
        if len(arguments) != len(interface.parameters):
            raise TypeError(f"expected {len(interface.parameters)} runtime arguments, got {len(arguments)}")
        inputs = tuple(arguments[parameter.position] for parameter in interface.inputs)
        outputs = tuple(arguments[parameter.position] for parameter in interface.outputs)
        self.prepare_call(inputs, outputs=outputs).compile()

    def __getattr__(self, name):
        return getattr(self.runtime, name)


class ProgramContext:
    def __init__(self, compiler: Path, directory: Path, *, language: str,
                 target: str = "triton", tuning_config: Path | None = None, device: int = 0):
        self.compiler = compiler
        self.directory = directory
        self.language = language
        self.target = {"triton": TritonTarget, "cutile": CuTileTarget}[target](device=device)
        self.target_name = target
        self.tuning_config = tuning_config
        self.generated: dict[str, CompiledArtifact] = {}
        self.tuning: list[dict] = []
        self.compiling = False
        self.compilation_observations: list[tuple[str, NativeObservation]] = []

    def compile(self, name: str, definition, *, constexprs=None):
        if self.language != "intent":
            raise ValueError("only Intent generation may invoke the Intent compiler")
        if not name.isidentifier() or name in self.generated:
            raise ValueError("each compile() needs a distinct literal identifier")
        program = intent.generate(definition, target=self.target, compiler=self.compiler,
                                  constexprs=constexprs, tuning_config=self.tuning_config)
        artifact = program.materialize()
        if self.target_name == "cutile":
            provider = artifact.runtime.provider
            provider.tuning_options["single_run_timeout_sec"] = CUTILE_TUNING_LAUNCH_TIMEOUT_SECONDS

            def record_search(configs, result):
                self.tuning.append({"kernel": name, "declared": len(configs),
                                    "measured": len(result.successes),
                                    "failures": [(str(cfg), kind if isinstance(kind, str) else kind.__name__, message)
                                                 for cfg, kind, message in result.failures],
                                    "winner": str(result.best.config)})
            provider.observe_tuning = record_search
            # Compiler-owned trial buffers may copy state. Candidate host code
            # remains under CandidateTorchPolicy outside the runtime boundary.
            artifact.runtime.invocation_context = _disable_current_modes
        artifact.runtime = _ProgramRuntime(self, name, artifact.runtime)
        self.generated[name] = artifact
        return artifact

    @property
    def precompile_failures(self):
        return [{"kernel": name, "configuration": candidate.configuration,
                 "stage": candidate.stage, "error_type": candidate.error_type,
                 "error": candidate.message}
                for name, observed in self.compilation_observations
                for candidate in observed.candidates if candidate.status == "failed"]

    @contextmanager
    def compilation_only(self):
        if self.compiling:
            raise RuntimeError("submission native compilation is already active")
        self.compiling = True
        try:
            yield
        finally:
            self.compiling = False

    def native_observations(self):
        return {name: {
            "compilation": [asdict(observed) for kernel, observed in self.compilation_observations
                            if kernel == name],
            "latest": asdict(artifact.observation) if artifact.observation is not None else None,
        } for name, artifact in self.generated.items()}

    def load_source(self, filename: str):
        if self.language != "triton":
            raise ValueError("Intent generation must compile Intent definitions, not load Triton sources")
        path = self.directory / filename
        if path.parent != self.directory or path.suffix != ".py":
            raise ValueError("load_source() accepts an adjacent generated Python file")
        validate_program(path, language="triton", generated_source=True)
        # Agent-edited Triton may launch multiple kernels without returning
        # compiler debug metadata. Only its operator outputs are evaluated.
        return materialize_python_source(
            target_name="triton", source=path.read_text(), module_text="",
            entry_name=path.stem, device=self.target.device, backend_ir_collector=None)


class TuningBudget:
    """Apply the shared measurement and preparation policy to native autotuning."""

    def __init__(self, policy):
        self.policy = policy
        self.tuners = []
        self.executed = {}
        self.precompile_failures = []

    @contextmanager
    def compilation_only(self):
        original_jit = JITFunction.run
        original_autotuner = Autotuner.run
        autotuning = 0
        future_names = {}
        compilation_errors = []
        policy = self.policy

        class CompileExecutor(ThreadPoolExecutor):
            def submit(self, function, /, *args, **kwargs):
                def compile_with_policy():
                    with policy():
                        return function(*args, **kwargs)
                return super().submit(compile_with_policy)

        def compile_kernel(kernel, *args, **kwargs):
            kwargs["warmup"] = True
            try:
                compiled = original_jit(kernel, *args, **kwargs)
                if isinstance(compiled, triton.FutureKernel):
                    if not autotuning:
                        return compiled.result()
                    future_names[compiled] = kernel.__name__
                    return compiled
                # Triton initializes device handles on the first real launch,
                # inside the evaluator's GPU lock.
                return compiled
            except (OutOfResources, CompileTimeAssertionFailure, PTXASError) as error:
                if not autotuning:
                    raise
                # Match Triton's candidate-failure policy. Normal autotuning
                # still evaluates the same legal configurations and rejects these forms.
                self.precompile_failures.append({"kernel": kernel.__name__, "error": str(error)})
                compilation_errors.append(error)
                return None

        def compile_tuner(tuner, *args, **kwargs):
            nonlocal autotuning
            kwargs.pop("warmup", None)
            autotuning += 1
            try:
                error_count = len(compilation_errors)
                tuner.nargs = dict(zip(tuner.arg_names, args))
                compiled = []
                for configuration in tuner.prune_configs(kwargs):
                    meta = configuration.all_kwargs()
                    # Descriptor block shapes are part of the compiled argument
                    # type. Triton's warmup skips this normal run-time hook.
                    if configuration.pre_hook is not None:
                        configuration.pre_hook({**tuner.nargs, **kwargs, **meta})
                    compiled.append(tuner.fn.warmup(*args, **kwargs, **meta))
                resolved = []
                for kernel in compiled:
                    if isinstance(kernel, triton.FutureKernel):
                        try:
                            resolved.append(kernel.result())
                        except (OutOfResources, CompileTimeAssertionFailure, PTXASError) as error:
                            self.precompile_failures.append({"kernel": future_names[kernel], "error": str(error)})
                            compilation_errors.append(error)
                    elif kernel is not None:
                        resolved.append(kernel)
                # Return a resolved kernel, preserving the explicit-output
                # artifact interface. All candidate failures were inspected.
                if resolved:
                    return resolved[0]
                cause = compilation_errors[-1] if len(compilation_errors) > error_count else None
                raise RuntimeError("no legal autotune configuration is executable on the current device") from cause
            finally:
                autotuning -= 1

        JITFunction.run = compile_kernel
        Autotuner.run = compile_tuner
        try:
            # Expected per-configuration failures are handled above; unknown
            # failures still propagate from result() before this context exits.
            with CompileExecutor(max_workers=2) as executor:
                with triton.AsyncCompileMode(executor, ignore_errors=True):
                    yield
        finally:
            JITFunction.run = original_jit
            Autotuner.run = original_autotuner

    def _decorate(self, *args, **kwargs):
        kwargs["do_bench"] = self._measure
        kwargs["cache_results"] = False
        decorate = self._original(*args, **kwargs)

        def register(function):
            tuner = decorate(function)

            for name in ("pre_hook", "post_hook"):
                hook = getattr(tuner, name)
                provided = kwargs.get(name)
                trusted = provided is None or isinstance(getattr(provided, "__self__", None), TuningHooks)
                if trusted:
                    def runtime_hook(*arguments, _hook=hook, **keywords):
                        with _disable_current_modes():
                            return _hook(*arguments, **keywords)
                    setattr(tuner, name, runtime_hook)

            self.tuners.append(tuner)
            return tuner
        return register

    def _measure(self, function, *, quantiles):
        # Triton ranks lexicographically; use only the measured median. Its
        # failure sentinel starts with infinity and remains comparable.
        with _disable_current_modes():
            def candidate_call():
                with self.policy():
                    return function()
            import torch
            call = PreparedCall(candidate_call, lambda: None,
                                device=f"cuda:{torch.cuda.current_device()}")
            samples, _ = measure(call, Measurement(method="cuda_graph", warmup_ms=5, rep_ms=30))
            return [statistics.median(samples)]

    def __enter__(self):
        self._original = triton.autotune
        self._original_run = Autotuner.run

        def run(tuner, *args, **kwargs):
            compiled = self._original_run(tuner, *args, **kwargs)
            self.executed[tuner] = compiled
            return compiled

        triton.autotune = self._decorate
        Autotuner.run = run
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        triton.autotune = self._original
        Autotuner.run = self._original_run

    def records(self) -> list[dict]:
        return [{"kernel": tuner.base_fn.__name__, "declared": len(tuner.configs),
                 "measured": len(getattr(tuner, "configs_timings", {})),
                 "seconds": getattr(tuner, "bench_time", 0.0),
                 "winner": str(tuner.best_config) if hasattr(tuner, "best_config") else None}
                for tuner in self.tuners]


def validate_program(path: Path, *, language: str, generated_source: bool = False) -> None:
    tree = ast.parse(path.read_text(), filename=str(path))
    allowed = {"torch", "triton", "intent", "math", "functools", "typing", "collections", "dataclasses", "__future__"}
    if language == "intent":
        allowed.remove("triton")
    intent_names = set()
    torch_names = set()
    torch_result_types = {"max", "min"}
    torch_api = {"Tensor", "Size", "dtype", "device", "empty", "empty_like", "empty_strided", "zeros", "ones", "ones_like", "zeros_like", "std", "finfo", "iinfo", "is_tensor", "numel", "broadcast_to",
                 "promote_types", "result_type", "broadcast_shapes", "view_as_real", "view_as_complex",
                 "bool", "int", "int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64", "long", "short",
                 "float", "float16", "float32", "float64", "bfloat16", "half", "double", "complex64", "complex128",
                 "strided", "contiguous_format", "preserve_format", "channels_last"}
    parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
    for node in tree.body:
        if isinstance(node, ast.Import):
            intent_names.update(item.asname or item.name for item in node.names if item.name == "intent")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            torch_names.update(item.asname or item.name for item in node.names if item.name == "torch")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [item.name.split(".")[0] for item in node.names]
            if any(item.name.startswith("torch.") for item in node.names):
                raise ValueError("Torch imports are limited to allocation, tensor metadata and dtype APIs")
        elif isinstance(node, ast.ImportFrom):
            names = [node.module.split(".")[0]] if node.module else []
            if node.level:
                raise ValueError("candidate imports must not reach other programs or the evaluator")
            runtime_hooks = generated_source and node.module == "intent.runtime.triton" and all(item.name == "TuningHooks" for item in node.names)
            if node.module is not None and node.module.startswith("intent.") and node.module != "intent.language" and not runtime_hooks:
                raise ValueError("candidate author code may import only the public Intent language API")
            if node.module is not None and node.module.split(".")[0] == "torch":
                result_types = node.module == "torch.return_types" and all(
                    item.name in torch_result_types for item in node.names)
                if not result_types and (node.module != "torch" or any(item.name not in torch_api for item in node.names)):
                    raise ValueError("Torch imports are limited to allocation, tensor metadata and dtype APIs")
            if node.module == "intent" and any(item.name in {"compile", "compile_ir", "generate", "compile_shared_gpu"} for item in node.names):
                raise ValueError("compiler calls belong to context.compile(), not the candidate host")
        else:
            names = []
        if set(names) - allowed:
            raise ValueError(f"candidate import outside the language/host API allowlist: {names}")
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and node.id in torch_names:
            parent = parents.get(node)
            container = parents.get(parent)
            result_type = (isinstance(parent, ast.Attribute) and parent.attr == "return_types"
                           and isinstance(container, ast.Attribute) and container.value is parent
                           and container.attr in torch_result_types)
            if not result_type and (not isinstance(parent, ast.Attribute) or parent.value is not node or parent.attr not in torch_api):
                raise ValueError("Torch is available only through allocation, tensor metadata and dtype APIs")
        if isinstance(node, ast.Attribute) and (node.attr.startswith("__") or node.attr in {
            "open", "from_file", "fromfile", "tofile", "read_text", "read_bytes", "write_text", "write_bytes",
            "unlink", "rename", "mkdir", "rmdir", "iterdir", "glob"
        }):
            raise ValueError(f"candidate may not access files or runtime internals through {node.attr}")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in {
            "open", "exec", "eval", "compile", "__import__", "globals", "locals", "breakpoint", "getattr", "setattr", "delattr", "vars"
        }:
            raise ValueError(f"candidate may not use {node.func.id}()")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if isinstance(node.func.value, ast.Name) and node.func.value.id in intent_names and node.func.attr in {"compile", "compile_ir", "generate", "compile_shared_gpu"}:
                raise ValueError("compiler calls belong to context.compile(), not the candidate host")


def load_program(path: Path, *, language: str):
    validate_program(path, language=language)
    return load_module(path, "intent_agent_candidate")
