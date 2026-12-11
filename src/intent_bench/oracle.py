"""An explicit correctness environment; never a cross-device performance baseline."""
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import sys
import traceback

from compilerinfra_bench import evaluate_outputs, summarize_size_scaling

from .model import Result


def author_round(value, dtype):
    """Evaluate an explicit narrowing in the author program.

    The FP64 oracle normally keeps the value before a storage cast as its
    error reference. An intermediate author cast must feed its rounded bits
    into subsequent arithmetic, including when the result is widened again.
    """
    import torch

    with torch._C.DisableTorchFunction():
        if value.dtype == torch.float64 and dtype in (torch.float16, torch.bfloat16):
            # ATen can convert double via float on CPU. Round once on the
            # destination grid so float32 midpoint ties cannot alter the result.
            info = torch.finfo(dtype)
            precision = 1 - int(math.log2(info.eps))
            min_step = int(math.log2(info.tiny)) + 1 - precision
            exponent = torch.frexp(value).exponent
            one = value.new_ones(()).expand_as(value)
            step = torch.ldexp(one, (exponent - precision).clamp_min(min_step))
            value = (value / step).round() * step
        return value.to(dtype)


def validate_request(request, directory, rows):
    from .engine import assign_speedups
    from .execution import Workspace
    from .output import cpu_thread_env_variables, output_root

    rows = [Result(**row) if isinstance(row, dict) else row for row in rows]
    pending = [row for row in rows if row.metadata.get("oracle_capture")]
    if not pending:
        return rows
    environment = request.oracle_environment
    workspace = Workspace(environment, directory=output_root(environment.output_root) / "work")
    try:
        workspace.copy([directory / "artifacts/oracle"])
        workload = request.workload
        filename, separator, symbol = workload.partition(":")
        if Path(filename).is_file():
            workspace.copy([Path(filename).resolve()])
            workload = "./" + Path(filename).name + (separator + symbol if separator else "")
        local = replace(
            environment,
            transport="local",
            host=None,
            python=None,
            output_root=output_root(environment.output_root),
        )
        oracle_request = replace(request, workload=workload, environment=local, oracle_environment=None, output=None)
        (workspace.local / "request.json").write_text(json.dumps(oracle_request.record()))
        (workspace.local / "participants.json").write_text(
            json.dumps(
                [
                    {
                        "case": row.case,
                        "implementation": row.implementation,
                        "capture": row.metadata["oracle_capture"],
                        "permissions": row.metadata.get("numerical_permissions", {}),
                    }
                    for row in pending
                ]
            )
        )
        location = workspace.stage()
        code = workspace.run(
            [workspace.python, "-m", "intent_bench.oracle_worker", location],
            timeout=request.timeout,
            log=directory / "oracle.log",
            environment={
                **os.environ,
                **cpu_thread_env_variables(local.device, local.threads),
                "PYTHONDONTWRITEBYTECODE": "1",
            },
            cpu_affinity=local.cpus,
        )
        workspace.fetch("validation", directory / "artifacts/oracle-validation")
        if code:
            raise RuntimeError(f"oracle worker exited with code {code}; see {directory / 'oracle.log'}")
        validations = json.loads((directory / "artifacts/oracle-validation/results.json").read_text())
        indexed = {(item["case"], item["implementation"]): item for item in validations}
        for row in pending:
            verdict = indexed[row.case, row.implementation]
            row.correctness, row.status = verdict["correctness"], verdict["status"]
            row.error, row.traceback = verdict.get("error"), verdict.get("traceback")
            if "numerical_verdict" in verdict:
                row.metadata["numerical_verdict"] = verdict["numerical_verdict"]
            row.metadata["oracle_environment"] = {
                "name": environment.name,
                "host": environment.host,
                "device": verdict["device"],
                "actual_inputs_transferred": True,
            }
            row.stage = "complete" if row.status == "passed" else "correctness"
        scaling = summarize_size_scaling(
            [
                {"case": r.case, "implementation": r.implementation, "verdict": r.metadata.get("numerical_verdict")}
                for r in rows
            ]
        )
        if scaling:
            by_impl = {}
            for item in scaling.values():
                by_impl.setdefault(item["implementation"], []).append(item)
            for row in rows:
                if row.implementation in by_impl:
                    entries = by_impl[row.implementation]
                    row.metadata["size_scaling"] = entries[0] if len(entries) == 1 else entries
    except Exception as error:
        for row in pending:
            row.status = row.correctness = "reference_failed"
            row.stage = "correctness"
            row.error = f"{type(error).__name__}: {error}"
            row.traceback = traceback.format_exc()
    finally:
        workspace.close()
    assign_speedups(rows, request.baseline)
    return rows


def validate_run_directory(directory, oracle_environment, *, timeout=None):
    """Validate a previously captured `--defer-oracle` run directory against `oracle_environment`."""
    from .request import RunRequest
    from .results import read, save
    from .service import RunOutcome

    directory = Path(directory).resolve()
    payload = json.loads((directory / "results.json").read_text())
    if not isinstance(payload, dict) or not isinstance(payload.get("command"), dict):
        raise ValueError(f"{directory / 'results.json'} does not contain a serialized RunRequest command")
    raw_cmd = dict(payload["command"])
    raw_cmd["oracle_environment"] = None
    raw_cmd["defer_oracle"] = False
    base_request = RunRequest.read(raw_cmd)
    req = replace(
        base_request,
        oracle_environment=oracle_environment,
        timeout=timeout if timeout is not None else base_request.timeout,
    )
    rows = validate_request(req, directory, read(directory))
    save(rows, directory, command=req.record())
    return RunOutcome(rows, directory)


def _align_actual(actual, expected):
    """Move result storage to the oracle device, without changing its dtype."""
    import numpy as np

    if isinstance(expected, dict):
        return {key: _align_actual(value, expected[key]) for key, value in actual.items()}
    if isinstance(expected, (tuple, list)):
        items = [_align_actual(a, e) for a, e in zip(actual, expected, strict=True)]
        return tuple(items) if isinstance(actual, tuple) else items
    torch = sys.modules.get("torch")
    if torch is not None and isinstance(expected, torch.Tensor):
        if isinstance(actual, np.ndarray):
            from .storage import numpy_storage

            raw, offset = numpy_storage(actual)
            aliases = {
                "bool": "bool",
                "float16": "float16",
                "float32": "float32",
                "float64": "float64",
                "bfloat16": "bfloat16",
                "float8_e4m3fn": "float8_e4m3fn",
                "float8_e5m2": "float8_e5m2",
                "int8": "int8",
                "uint8": "uint8",
                "int16": "int16",
                "uint16": "uint16",
                "int32": "int32",
                "uint32": "uint32",
                "int64": "int64",
                "uint64": "uint64",
            }
            if actual.dtype.name not in aliases:
                raise TypeError(f"oracle alignment does not support numpy dtype {actual.dtype!r}")
            dtype = getattr(torch, aliases[actual.dtype.name], None)
            if not isinstance(dtype, torch.dtype):
                raise TypeError(
                    f"oracle alignment: dtype {actual.dtype.name!r} is not supported by torch {torch.__version__}"
                )
            base = torch.from_numpy(raw).view(dtype)
            actual = base.as_strided(
                actual.shape,
                tuple(s // actual.itemsize for s in actual.strides),
                offset // actual.itemsize,
            )
        return actual.to(expected.device)
    return actual


def validate_captured(request, root, participants):
    from .engine import apply_canonicalize, execute_dual_oracle, resolve_tolerance_spec
    from .loading import load_workload
    from .model import Case
    from .storage import read_tree

    environment = request.environment
    from .output import cpu_thread_env_variables

    os.environ.update(cpu_thread_env_variables(environment.device, environment.threads))
    if environment.cpus is not None:
        cpus = set(environment.cpus)
        if cpus and not cpus.issubset(os.sched_getaffinity(0)):
            try:
                from weft_core.cpu import bind_cpus

                bind_cpus(sorted(cpus))
            except Exception:
                pass
        if not cpus or not cpus.issubset(os.sched_getaffinity(0)):
            raise ValueError("oracle CPUs must be a nonempty subset of the worker's allowed CPUs")
        os.sched_setaffinity(0, cpus)
    workload = load_workload(request.workload)
    if (torch := sys.modules.get("torch")) is not None:
        torch.set_num_threads(environment.threads)
    rows, references = [], {}
    for participant in participants:
        captured = participant["capture"]
        folder = root / "oracle" / captured["case"]
        row = {
            "case": participant["case"],
            "implementation": participant["implementation"],
            "device": environment.device,
            "status": "reference_failed",
            "correctness": "reference_failed",
        }
        try:
            if captured["case"] not in references:
                case = Case(**json.loads((folder / "case.json").read_text()))
                values = read_tree(folder / "inputs")
                if workload.oracle is None:
                    raise ValueError("selected workload has no independent oracle")
                expected, fp64_expected, oracle_spec = execute_dual_oracle(workload, case, values, environment)
                references[captured["case"]] = (case, values, expected, fp64_expected, oracle_spec)
            case, values, expected, fp64_expected, oracle_spec = references[captured["case"]]
            actual = read_tree(folder / captured["actual"])
            actual = _align_actual(actual, expected)
            call_tolerance = read_tree(folder / captured["tolerance"]) if "tolerance" in captured else None
            spec = resolve_tolerance_spec(workload, case, values, call_tolerance, oracle_spec)
            perms = participant.get("permissions") or {}
            sentinel_info = captured.get("sentinel")
            sentinel_proxy = None
            if isinstance(sentinel_info, dict):
                class _CapturedSentinel:
                    @staticmethod
                    def verify():
                        return int(sentinel_info.get("checked", 0)), sentinel_info.get("error")

                sentinel_proxy = _CapturedSentinel()
            canon_actual = apply_canonicalize(workload.canonicalize, actual, case)
            canon_ref = apply_canonicalize(workload.canonicalize, expected, case)
            canon_fp64 = apply_canonicalize(workload.canonicalize, fp64_expected, case)
            verdict = evaluate_outputs(
                canon_actual,
                canon_ref,
                canon_fp64,
                spec=spec,
                permissions=perms,
                reference_source="oracle",
                sentinel_guard=sentinel_proxy,
                check_signed_zero=workload.check_signed_zero,
            )
            row["numerical_verdict"] = verdict.to_dict()
            if verdict.passed:
                row.update(status="passed", correctness="passed")
            else:
                row.update(status="numerical_failed", correctness="failed", error=verdict.summary)
        except AssertionError as error:
            row.update(status="numerical_failed", correctness="failed", error=str(error))
        except Exception as error:
            row.update(error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
        rows.append(row)
    return rows
