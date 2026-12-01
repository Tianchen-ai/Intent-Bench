"""Measurement and declarative query adapter for CompilerInfra products."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

from compilerinfra_bench import WorkloadDeclaration, parse_exits_mapping

from .discovery import describe_implementation
from .environments import load_environment
from .exits import override_product_exits, product_exits
from .model import Measurement
from .registry import build_registry, workloads
from .request import RunRequest
from .service import run


def _resolve_suite_and_exits(raw_exits: Any):
    if raw_exits is None:
        return workloads(), product_exits()
    parsed = parse_exits_mapping(raw_exits, origin="compilerinfra-agent")
    if parsed == product_exits():
        return workloads(), parsed
    return build_registry(parsed), parsed


def bench_list(
    *,
    exits: Any = None,
    family: str | None = None,
    exit: str | None = None,
    device_kind: str | None = None,
) -> dict[str, Any]:
    suite, parsed_exits = _resolve_suite_and_exits(exits)
    entries = suite.list_entries(
        exits=parsed_exits,
        family=family,
        exit_filter=exit,
        device_kind=device_kind,
    )
    for row in entries:
        row["implementations"] = [i for i in row["implementations"] if not i.startswith("intent:")]
    return {
        "count": len(entries),
        "exits": {
            k: {"device_kind": v.device_kind, "at": v.at, "valid": v.valid}
            for k, v in parsed_exits.items()
        },
        "workloads": entries,
    }


def _build_reproduce_commands(
    workload: str,
    entry: dict[str, Any],
    cases: list[dict[str, Any]],
    details: list[dict[str, Any]],
) -> dict[str, str]:
    default_case = cases[0]["name"] if cases else ""
    dev_for_kind = {"cuda": "cuda:0", "mlu": "mlu:0", "cpu": "cpu"}
    tier_excluded = {
        (item["implementation"], dk)
        for item in entry.get("semantic_comparisons", ())
        if item.get("tier") not in (None, "default")
        for dk in item.get("device_kinds", ())
    }
    reproduce: dict[str, str] = {}
    for ex_item in entry.get("exits", ()):
        if not ex_item.get("valid", True):
            continue
        ex_name = ex_item["exit"]
        impl_name = ex_item["implementation"]
        dk = ex_item["device_kind"]
        dev = dev_for_kind.get(dk, dk)
        rank = {"library": 0, "eager": 1, "compiled": 2} if dk == "mlu" else {"compiled": 0, "library": 1, "eager": 2}
        candidates = [
            d
            for d in details
            if d.get("kind") == "library"
            and dk in d.get("device_kinds", ())
            and (d["name"], dk) not in tier_excluded
        ]
        candidates.sort(key=lambda d: rank.get(d.get("category", "eager"), 3))
        case_arg = f" --case {default_case}" if default_case else ""
        if candidates:
            ref = candidates[0]["name"]
            reproduce[ex_name] = (
                f"INTENT_ROOT=<Intent> intent-bench run {workload} --device {dev}{case_arg} "
                f"--impl {impl_name},{ref} --baseline {ref}"
            )
        else:
            reproduce[ex_name] = (
                f"INTENT_ROOT=<Intent> intent-bench run {workload} --device {dev}{case_arg} "
                f"--impl {impl_name} --check-only"
            )
    return reproduce


def bench_describe(*, workload: str, exits: Any = None) -> dict[str, Any]:
    suite, parsed_exits = _resolve_suite_and_exits(exits)
    with override_product_exits(parsed_exits):
        entry = suite.describe_entry(workload, exits=parsed_exits)
        entry["implementations"] = [
            item for item in entry["implementations"] if not item.startswith("intent:")
        ]
        decl: WorkloadDeclaration = suite[workload]
        if "case" in decl.metadata:
            cases = [{"name": decl.metadata["case"], "parameters": {}}]
        else:
            built = decl.build()
            cases = [{"name": c.name, "parameters": dict(c.parameters)} for c in built.cases]
        descriptions = decl.metadata.get("implementation_descriptions", {})
        entry["cases"] = cases
        entry["implementation_details"] = [
            {
                **describe_implementation(item),
                **({"description": descriptions[item]} if item in descriptions else {}),
            }
            for item in entry["implementations"]
        ]
        entry["reproduce"] = _build_reproduce_commands(
            workload, entry, cases, entry["implementation_details"]
        )
    return entry


def measure(candidate):
    selection = candidate["workload"]
    env = load_environment(selection.get("environment"))
    if env.transport == "ssh":
        raise ValueError(
            "open and measure the installed candidate on the execution host"
        )
    options = {
        **env.options,
        "compilerinfra": {
            "library": candidate["library"],
            "configuration": candidate["configuration"],
            "candidate": candidate["candidate"],
            "artifact_file": candidate.get("artifact_file"),
        },
    }
    if "row_id" in selection:
        options["compilerinfra"]["row_id"] = selection["row_id"]
    env = replace(env, python=candidate["python"], options=options)
    request = RunRequest(
        selection["name"],
        tuple(selection["implementations"]),
        env,
        Measurement(**selection.get("measurement", {})),
        baseline=selection.get("baseline"),
        cases=tuple(selection["cases"]),
        output=Path(candidate["output_dir"]),
    )
    outcome = run(request)
    result = {"directory": str(outcome.directory), "exit_code": outcome.exit_code}
    if candidate.get("artifact_file"):
        from .results import record

        result["measurements"] = []
        for raw in outcome.results:
            row = raw if isinstance(raw, dict) else record(raw)
            actual = row["metadata"].get("selection")
            if not isinstance(actual, dict) or "runtime_identity" not in actual:
                continue
            result["measurements"].append(
                dict(
                    measurement_receipt=row["metadata"].get("measurement_receipt"),
                    case=row["case"],
                    status=row["status"],
                    runtime_identity=actual.get("runtime_identity"),
                    row_id=actual.get("winner_row_id"),
                    artifact_sha256=actual.get("artifact_sha256"),
                    measured_ns=(
                        row["median_ms"] * 1e6 if row["median_ms"] is not None else None
                    ),
                )
            )
    return result
