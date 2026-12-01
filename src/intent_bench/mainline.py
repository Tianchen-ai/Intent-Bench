"""Product checks consume V2 author programs (`Intent/examples/`) through the public local JIT."""
from __future__ import annotations

import time
import traceback

from .exits import resolve_backend_device
from .implementations.v2_program import prepare as prepare_v2_program
from .model import Case, Result
from .workloads.author_inputs import PROGRAM_DESCRIPTIONS, inputs as author_inputs


def check_program(request):
    env = request.environment
    if len(request.implementations) != 1 or not request.implementations[0].startswith("intent-v2:"):
        raise ValueError("a program check requires one explicit V2 backend (intent-v2:<exit>)")
    impl_name = request.implementations[0]
    backend = impl_name.partition(":")[2]
    name = request.workload.rsplit("/", 1)[-1]
    if name not in PROGRAM_DESCRIPTIONS:
        raise ValueError(f"unknown author program: {name}")
    device = resolve_backend_device(env, backend, is_v2_exit=True)
    row = Result(request.workload, "mainline", "author", {}, impl_name, device=device, stage=request.stage)
    start = time.perf_counter()
    call = None
    try:
        vals = author_inputs(name, request.seed)
        if request.stage == "source":
            from .intent_examples import load_intent_examples

            sym = "moe_alignment_into" if name == "moe_alignment" else name
            getattr(load_intent_examples(env), sym)
            row.status = "generated"
        else:
            call = prepare_v2_program(name, backend, Case("author"), vals, env)
            if call.compile is not None:
                call.compile()
            if request.stage == "run":
                call.launch()
                row.status = "executed"
            else:
                row.status = "compiled"
        row.metadata["note"] = "Author entry check; execution alone does not establish numerical correctness."
    except Exception as error:
        row.stage = getattr(error, "stage", request.stage)
        row.status = (
            "execution_failed"
            if row.stage in {"run", "provider_invocation", "provider_tuning"}
            else "compilation_failed"
        )
        row.error = str(error)
        row.traceback = traceback.format_exc()
    finally:
        row.stages_seconds[request.stage] = time.perf_counter() - start
        if call is not None and call.close is not None:
            call.close()
    return row
