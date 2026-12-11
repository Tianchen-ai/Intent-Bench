from __future__ import annotations

import math
import platform
import sys
import time
import traceback
from dataclasses import asdict, replace
from typing import Any, Sequence

import numpy as np
from compilerinfra_bench import (
    collect_device_provenance,
    collect_provenance,
    compare_latency,
    device_window,
    evaluate_outputs,
    execute_timed_stages,
    find_device_adapter,
    measure_call,
    fp64_execution,
    promote_fp64,
    reset_call,
    run_dual_oracle,
    summarize_size_scaling,
    synchronize_call,
)

from .model import Case, Environment, Implementation, Measurement, PreparedCall, Result, Workload
from .trees import clone


def _loaded_sdk_provenance() -> dict[str, Any] | None:
    try:
        from compilerinfra import sdk_provenance

        return sdk_provenance()
    except Exception:
        return None


def _record_provenance(row: Result, call: Any, env: Environment, *, error: BaseException | None = None) -> None:
    call_prov = None
    if call is not None and getattr(call, "provenance", None) is not None:
        raw = call.provenance
        call_prov = raw() if callable(raw) else raw
    elif error is not None and getattr(error, "provenance", None) is not None:
        raw = error.provenance
        call_prov = raw() if callable(raw) else raw
    target_device = row.device or (call.device if call is not None else "") or env.device
    dev_prov = {}
    try:
        dev_prov = collect_device_provenance(target_device)
    except Exception:
        dev_prov = {}
    row.metadata["provenance"] = collect_provenance(
        call_prov,
        sdk_provenance=_loaded_sdk_provenance(),
        device_provenance=dev_prov,
    )


def execute_dual_oracle(
    workload: Workload,
    case: Case,
    inputs: Any,
    env: Environment,
) -> tuple[Any, Any, Any]:
    """Run the workload oracle in case dtype and in FP64."""
    if isinstance(workload.oracle, Implementation):
        reference_call = None
        fp64_call = None
        try:
            reference_call = workload.oracle.prepare(case, clone(inputs), env)
            if reference_call.compile:
                reference_call.compile()
            with device_window(reference_call.device):
                reset_call(reference_call)
                reference_call.launch()
                synchronize_call(reference_call)
                expected = clone(reference_call.result())
            oracle_spec = reference_call.tolerance
        finally:
            if reference_call is not None and reference_call.close:
                reference_call.close()

        if workload.fp64_oracle is not None:
            fp64_expected = workload.fp64_oracle(case, clone(inputs))
            return expected, fp64_expected, oracle_spec

        def _run_impl_on_env(promoted_inputs: Any, target_env: Environment) -> Any:
            nonlocal fp64_call
            try:
                fp64_call = workload.oracle.prepare(case, promoted_inputs, target_env)
                if fp64_call.compile:
                    fp64_call.compile()
                with device_window(fp64_call.device):
                    reset_call(fp64_call)
                    fp64_call.launch()
                    synchronize_call(fp64_call)
                    return fp64_call.result()
            finally:
                if fp64_call is not None and fp64_call.close:
                    fp64_call.close()
                    fp64_call = None

        def _exec_with_oom_fallback(raw_in: Any) -> Any:
            torch_mod = sys.modules.get("torch")
            oom_cls = getattr(getattr(torch_mod, "cuda", None), "OutOfMemoryError", ())
            try:
                return _exec_fp64_impl(lambda p: _run_impl_on_env(p, env), raw_in)
            except oom_cls:
                import gc

                gc.collect()
                torch_mod.cuda.empty_cache()
                try:
                    return _exec_fp64_impl(lambda p: _run_impl_on_env(p, env), raw_in)
                except oom_cls:
                    gc.collect()
                    torch_mod.cuda.empty_cache()
                    cpu_in = _move_tree_to_cpu(raw_in)
                    return _exec_fp64_impl(lambda p: _run_impl_on_env(p, replace(env, device="cpu")), cpu_in)

        _, raw_fp64 = run_dual_oracle(
            lambda _: expected,
            inputs,
            clone_fn=clone,
            fp64_oracle_fn=_exec_with_oom_fallback,
        )
        fp64_expected = clone(raw_fp64)
        return expected, fp64_expected, oracle_spec

    if getattr(workload.oracle, "_torch_oracle", False):
        from .workloads._domain_common import to_torch_data

        inputs = to_torch_data(inputs)
    expected, fp64_expected = run_dual_oracle(
        lambda inp: workload.oracle(case, inp),
        inputs,
        clone_fn=clone,
        fp64_oracle_fn=(lambda inp: workload.fp64_oracle(case, inp)) if workload.fp64_oracle is not None else None,
    )
    return expected, fp64_expected, None


def _move_tree_to_cpu(value: Any) -> Any:
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None and isinstance(value, torch_mod.Tensor):
        return value.detach().cpu()
    if isinstance(value, tuple):
        return tuple(_move_tree_to_cpu(v) for v in value)
    if isinstance(value, list):
        return [_move_tree_to_cpu(v) for v in value]
    if isinstance(value, dict):
        return {k: _move_tree_to_cpu(v) for k, v in value.items()}
    if hasattr(value, "__dataclass_fields__") and not isinstance(value, type):
        try:
            return type(value)(**{k: _move_tree_to_cpu(getattr(value, k)) for k in value.__dataclass_fields__})
        except (ValueError, TypeError):
            return clone(value)
    return clone(value)


def _exec_fp64_impl(runner, raw_inputs):
    promoted = promote_fp64(raw_inputs, preserve_narrow_inputs=True)
    with fp64_execution():
        return runner(promoted)


def apply_canonicalize(canonicalize, value: Any, case: Case) -> Any:
    if canonicalize is None or value is None:
        return value
    import inspect

    sig = inspect.signature(canonicalize)
    if len(sig.parameters) >= 2:
        return canonicalize(value, case)
    return canonicalize(value)


def resolve_tolerance_spec(workload: Workload, case: Case, inputs: Any, call_tol: Any, oracle_tol: Any) -> Any:
    spec = workload.tolerance(case, inputs) if callable(workload.tolerance) else workload.tolerance
    if spec is not None:
        return spec
    if call_tol is not None:
        return call_tol
    return oracle_tol


def _batch_short_cuda_graph(call: PreparedCall, settings: Measurement) -> Measurement:
    if (not settings.enabled or settings.scope != "operator" or
            settings.method not in ("auto", "cuda_graph") or settings.cache != "warm" or
            not call.device.startswith("cuda") or call.native_measure is not None or
            (call.reset is not None and not call.replayable)):
        return settings

    adapter = find_device_adapter(call.device)
    floor_us = adapter.timer_floor_us(call.device, "cuda_graph")
    launches = None
    launch = call.launch

    def measure(sampling):
        nonlocal launches
        graph_settings = replace(sampling, method="cuda_graph")
        if launches is None:
            # Triton testing.do_bench and do_bench_cudagraph first estimate
            # latency with CUDA events; the latter captures multiple calls
            # between a pair of events and divides by the replay count.
            # https://github.com/triton-lang/triton/blob/main/python/triton/testing.py
            pilot, _ = measure_call(call, replace(graph_settings, samples=5, warmup=1))
            single_us = float(np.median(pilot)) * 1000
            # Batch durations within 64 event quanta (32 us on CUDA), where
            # the single-call clock contributes a material relative error.
            launches = 32 if single_us <= 64 * floor_us else 1

        def launch_batch():
            for _ in range(launches):
                launch()

        graph_call = replace(call, launch=launch_batch) if launches > 1 else call
        samples, _ = measure_call(graph_call, graph_settings)
        call.metadata["graph_calls_per_replay"] = launches
        if launches > 1:
            call.metadata["timer_floor_us"] = floor_us / launches
            call.timing = "cuda_graph_batch"
        else:
            call.timing = "cuda_graph"
        return [duration / launches for duration in samples]

    call.native_measure = measure
    return replace(settings, method="native")


def benchmark(
    workload: Workload,
    implementations: Sequence[str | Implementation] | None = None,
    *,
    environment: Environment | None = None,
    measurement: Measurement | None = None,
    baseline: str | None = None,
    seed: int = 0,
    observer=None,
    oracle_output=None,
):
    from .output import apply_toolchain_env

    env = environment or Environment()
    with apply_toolchain_env(env):
        return _benchmark_impl(
            workload,
            implementations,
            environment=env,
            measurement=measurement,
            baseline=baseline,
            seed=seed,
            observer=observer,
            oracle_output=oracle_output,
        )


def _empty_batch_latency(workload, case, impl, env, settings, seed, method):
    """Measure the same eager entry point on empty output, inside its device window."""
    spec = workload.variant_semantics
    if (not spec or not spec.batch_axis or impl.name not in ("torch", "aten:source")
            or method != "cpu_monotonic" or settings.scope != "operator"):
        return {}
    parameters = {**spec.defaults, **case.parameters}
    batch = parameters.get("batch_shape")
    if batch is None:
        parameters[spec.batch_axis] = 0
    elif batch:
        parameters["batch_shape"] = (0, *batch[1:])
    else:
        # With all batch axes removed, use an empty tensor of the same rank.
        axis = next((k for k, role in spec.axes.items() if role != "batch"), None)
        if axis is None:
            return {}
        parameters[axis] = 0
    empty = replace(case, parameters=parameters)
    probe = None
    try:
        inputs = workload.inputs(empty, seed)
        if workload.prepare_inputs:
            inputs = workload.prepare_inputs(empty, inputs, env)
        probe = impl.prepare(empty, inputs, env)
        if probe.timing != method or probe.native_measure is None:
            return {}
        if probe.compile:
            probe.compile()
        probe.launch()
        output = probe.result()
        if not hasattr(output, "shape") or 0 not in output.shape:
            return {}
        samples, _ = measure_call(probe, replace(settings, warmup=2, samples=7))
        return {"reference_call_overhead_us": float(np.median(samples)) * 1000,
                "reference_overhead_probe": parameters}
    except (ValueError, TypeError, RuntimeError, IndexError, ZeroDivisionError) as error:
        # A reference may require a nonempty batch. Its normal measurement stands.
        return {"reference_overhead_unavailable": str(error)}
    finally:
        if probe is not None and probe.close:
            probe.close()


def _benchmark_impl(
    workload: Workload,
    implementations: Sequence[str | Implementation] | None = None,
    *,
    environment: Environment | None = None,
    measurement: Measurement | None = None,
    baseline: str | None = None,
    seed: int = 0,
    observer=None,
    oracle_output=None,
):
    env, settings = environment or Environment(), measurement or Measurement()
    if oracle_output is not None and not workload.materialized_inputs:
        raise NotImplementedError(
            "this workload constructs inputs inside its implementation adapter; "
            "expose actual workload inputs before selecting an oracle environment"
        )
    if env.threads < 1:
        raise ValueError("threads must be positive")
    torch_module = sys.modules.get("torch")
    if torch_module is not None:
        torch_module.set_num_threads(env.threads)
    selected = [
        workload.implementations[x] if isinstance(x, str) else x
        for x in (implementations if implementations is not None else workload.implementations)
    ]
    if not selected or len({i.name for i in selected}) != len(selected):
        raise ValueError("select at least one implementation with unique names")
    selected_names = {i.name for i in selected}
    if baseline is None and workload.default_baseline is not None:
        if implementations is None or workload.default_baseline in selected_names:
            baseline = workload.default_baseline
    if baseline is not None and baseline not in selected_names:
        raise ValueError(f"baseline {baseline!r} must be selected")

    results: list[Result] = []
    for case_index, case in enumerate(workload.cases):
        inputs = expected = fp64_expected = oracle_spec = None
        input_error = oracle_error = None
        try:
            inputs = workload.inputs(case, seed)
            if workload.prepare_inputs is not None:
                inputs = workload.prepare_inputs(case, inputs, env)
            if oracle_output is not None:
                import json
                from .storage import write_tree

                captured = oracle_output / f"case-{case_index}"
                write_tree(inputs, captured / "inputs")
                descriptor = {"name": case.name, "parameters": dict(case.parameters)}
                if case.variant is not None:
                    descriptor.update(variant=case.variant, primary_case=case.primary_case)
                (captured / "case.json").write_text(json.dumps(descriptor))
        except Exception as error:
            input_error = error

        if input_error is None and workload.oracle is not None and oracle_output is None:
            try:
                expected, fp64_expected, oracle_spec = execute_dual_oracle(workload, case, inputs, env)
            except Exception as error:
                oracle_error = error

        indexed_results: dict[int, Result] = {}
        for impl_index, impl in enumerate(selected):
            row = Result(
                workload.name,
                workload.family,
                case.name,
                dict(case.parameters),
                impl.name,
                device=env.device,
                scope=settings.scope,
                baseline=baseline,
                metadata={
                    "seed": seed,
                    "machine": platform.node(),
                    "platform": platform.platform(),
                    "controller_machine": platform.node(),
                    "threads": env.threads,
                    **({"variant": case.variant, "primary_case": case.primary_case}
                       if case.variant is not None else {}),
                    "compiler": env.compiler,
                },
            )
            if oracle_error is not None:
                row.metadata["reference_error"] = f"{type(oracle_error).__name__}: {oracle_error}"
            call = None
            try:
                if input_error is not None:
                    raise input_error
                row.stage = "prepare"
                if observer:
                    observer(row)
                started = time.perf_counter()
                call = impl.prepare(case, clone(inputs), env)
                if settings.scope == "host_call" and call.host_run is not None:
                    call = replace(
                        call,
                        launch=call.host_run,
                        result=call.host_result or call.result,
                        native_measure=None,
                        scopes=("host_call",),
                    )
                row.stages_seconds["prepare"] = time.perf_counter() - started
                row.device = call.device
                row.metadata.update(call.metadata)
                row.metadata["measurement_contract"] = "operator-v1" if settings.scope == "operator" else "host-call-v1"
                adapter = find_device_adapter(call.device)
                if adapter is not None:
                    row.metadata.update(adapter.describe_device(call.device))
                if settings.scope not in call.scopes:
                    raise ValueError("implementation does not support the selected call scope")

                def _on_stage(stage_name: str) -> None:
                    row.stage = stage_name
                    if observer:
                        observer(row)

                execution_settings = _batch_short_cuda_graph(call, settings)
                with execute_timed_stages(
                    call,
                    execution_settings,
                    on_stage=_on_stage,
                ) as (timed_stages, samples, method_name):
                    row.stages_seconds.update(timed_stages)
                    if settings.enabled:
                        row.method = method_name
                        row.metadata.update(call.metadata)
                        row.samples_ms = [float(x) for x in samples]
                        row.median_ms = float(np.median(samples))
                        if impl.name == baseline and case.variant and case.variant != "primary":
                            row.metadata.update(_empty_batch_latency(
                                workload, case, impl, env, settings, seed, method_name))
                        row.iqr_ms = float(np.percentile(samples, 75) - np.percentile(samples, 25))
                        if workload.work is not None:
                            work = workload.work(case)
                            if settings.throughput == "tflops" and "flops" in work:
                                row.metrics["tflops"] = work["flops"] / row.median_ms / 1e9
                            if settings.throughput == "gbps" and "bytes" in work:
                                row.metrics["gbps"] = work["bytes"] / row.median_ms / 1e6
                    row.stage = "correctness"
                    if call.metadata.get("graph_calls_per_replay", 1) > 1:
                        reset_call(call)
                        call.launch()
                        synchronize_call(call)
                    perms = call.permissions() if callable(call.permissions) else (call.permissions or {})
                    if perms:
                        row.metadata["numerical_permissions"] = perms
                    if oracle_output is not None:
                        from .storage import write_tree

                        capture_meta: dict[str, Any] = {
                            "case": f"case-{case_index}",
                            "actual": f"actual-{impl_index}",
                        }
                        if call.sentinel_guard is not None:
                            sentinel_checked, sentinel_err = call.sentinel_guard.verify()
                            capture_meta["sentinel"] = {
                                "checked": int(sentinel_checked),
                                "error": sentinel_err,
                            }
                        if call.tolerance is not None:
                            write_tree(call.tolerance, captured / f"tolerance-{impl_index}")
                            capture_meta["tolerance"] = f"tolerance-{impl_index}"
                        write_tree(call.result(), captured / f"actual-{impl_index}")
                        row.metadata["oracle_capture"] = capture_meta
                    elif oracle_error is not None:
                        row.correctness = "reference_failed"
                        row.metadata["reference_error"] = f"{type(oracle_error).__name__}: {oracle_error}"
                        row.error = row.metadata["reference_error"]
                    elif workload.oracle is not None:
                        raw_actual = call.result()
                        ref_value = expected
                        ref_source = "oracle"
                        spec = resolve_tolerance_spec(workload, case, inputs, call.tolerance, oracle_spec)
                        try:
                            canon_actual = apply_canonicalize(workload.canonicalize, raw_actual, case)
                            canon_ref = apply_canonicalize(workload.canonicalize, ref_value, case)
                            canon_fp64 = apply_canonicalize(workload.canonicalize, fp64_expected, case)
                        except AssertionError as canon_err:
                            row.correctness = "failed"
                            row.error = f"hard_check_bug: {canon_err} (this is a bug)"
                            row.metadata["numerical_verdict"] = {
                                "passed": False,
                                "criterion": "hard_canonicalize",
                                "reference_source": ref_source,
                                "permissions": dict(perms),
                                "unwritten_checked": 0,
                                "next_action": row.error,
                                "summary": row.error,
                                "leaves": [],
                            }
                        else:
                            verdict = evaluate_outputs(
                                canon_actual,
                                canon_ref,
                                canon_fp64,
                                spec=spec,
                                permissions=perms,
                                reference_source=ref_source,
                                sentinel_guard=call.sentinel_guard,
                                check_signed_zero=workload.check_signed_zero,
                            )
                            row.metadata["numerical_verdict"] = verdict.to_dict()
                            if verdict.passed:
                                row.correctness = "passed"
                            else:
                                row.correctness = "failed"
                                row.error = verdict.summary
                    row.status = {
                        "passed": "passed",
                        "failed": "numerical_failed",
                        "unchecked": "unchecked",
                        "reference_failed": "reference_failed",
                    }[row.correctness]
                    _record_provenance(row, call, env)
                    if call.tuning_report is not None:
                        row.metadata["selection"] = call.tuning_report()
                    if call.compiler_observations is not None:
                        row.stage = "observation"
                        row.metadata["compiler_observations"] = [
                            asdict(observation) for observation in call.compiler_observations()
                        ]
                    row.stage = "complete"
            except Exception as error:
                row.status = getattr(
                    error,
                    "status",
                    {
                        "inputs": "input_failed",
                        "prepare": "preparation_failed",
                        "native_compile": "compilation_failed",
                        "first_call": "execution_failed",
                        "correctness": "validation_failed",
                        "measurement": "measurement_failed",
                        "observation": "observation_failed",
                    }.get(row.stage, "execution_failed"),
                )
                if isinstance(error, (ImportError, ModuleNotFoundError)):
                    row.status = "environment_missing"
                if getattr(error, "stage", None):
                    row.stage = str(error.stage)
                    row.status = (
                        "execution_failed"
                        if row.stage in {"provider_invocation", "provider_tuning"}
                        else "compilation_failed"
                    )
                row.error = f"{type(error).__name__}: {error}"
                row.traceback = traceback.format_exc()
                try:
                    _record_provenance(row, call, env, error=error)
                except Exception:
                    pass
                observation = getattr(error, "observation", None)
                if observation is not None:
                    row.metadata["compiler_observation"] = asdict(observation)
            finally:
                if call is not None and call.close:
                    try:
                        call.close()
                    except Exception as error:
                        row.metadata["close_error"] = str(error)
                        if row.status in {"passed", "unchecked"}:
                            row.status, row.error = "cleanup_failed", str(error)
            indexed_results[impl_index] = row
            if observer:
                observer(row)

        case_results = [indexed_results[i] for i in range(len(selected))]
        assign_speedups(case_results, baseline)
        results.extend(case_results)
        if observer:
            for row in case_results:
                observer(row)

    scaling = summarize_size_scaling(
        [
            {"case": r.case, "implementation": r.implementation, "verdict": r.metadata.get("numerical_verdict")}
            for r in results
        ]
    )
    if scaling:
        by_impl: dict[str, list[dict[str, Any]]] = {}
        for item in scaling.values():
            by_impl.setdefault(item["implementation"], []).append(item)
        for row in results:
            if row.implementation in by_impl:
                entries = by_impl[row.implementation]
                row.metadata["size_scaling"] = entries[0] if len(entries) == 1 else entries

    return results


def assign_speedups(rows, baseline):
    """Use only a numerically checked baseline from the same measured device."""
    for row in rows:
        anchors = [
            anchor
            for anchor in rows
            if anchor.case == row.case
            and anchor.implementation == baseline
            and anchor.status == "passed"
            and anchor.correctness == "passed"
            and anchor.median_ms
        ]
        if not anchors:
            continue
        anchor = anchors[0]
        if (
            row.status == "passed"
            and row.correctness == "passed"
            and row.median_ms
            and row.device == anchor.device
            and row.method == anchor.method
            and row.scope == anchor.scope
            and row.metadata.get("cache_policy") == anchor.metadata.get("cache_policy")
            and row.metadata.get("timing_boundary") == anchor.metadata.get("timing_boundary")
        ):
            row.baseline_ms = anchor.median_ms
            row.speedup = anchor.median_ms / row.median_ms
            if all(math.isfinite(x) and x > 0 for group in (row.samples_ms, anchor.samples_ms) for x in group):
                floor_us = max(r.metadata.get("timer_floor_us", 0.0) for r in (row, anchor))
                comparison = compare_latency([(row.samples_ms, anchor.samples_ms)], resolution=floor_us / 1000)
                if comparison is not None:
                    row.latency_comparison = asdict(comparison)
