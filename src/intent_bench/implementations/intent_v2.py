"""Convert a public V2 prepared call to the Bench operator protocol across all product exits."""

from __future__ import annotations

from functools import partial

from compilerinfra_bench import transfer_to_device, transfer_to_host

from ..exits import resolve_backend_device, v2_exit_names
from ..model import Implementation
from .v2_program import bind_definition


def prepare(definition, args, env, backend="triton"):
    device = resolve_backend_device(env, backend, is_v2_exit=True)
    target = env.options.get("compilerinfra", {})
    if device == "cpu":
        bound_args = tuple(transfer_to_host(args, "cpu", to_numpy=True))
        entry = "prepared_native_sequence"
    else:
        bound_args = tuple(transfer_to_device(args, device))
        entry = "prepared_launch"
    return bind_definition(
        definition,
        backend,
        bound_args,
        env,
        device,
        author_program=getattr(definition, "name", None) or getattr(definition, "__name__", None),
        extra_metadata={"candidate": target.get("candidate"), "operator_entry": entry},
    )


def registrations(resolve_definition, *, workload_tag: str | None = None):
    """Register intent-v2:<exit> implementations dynamically for every declared product exit."""

    def _prepare_exit(backend, case, inputs, env):
        import inspect

        defn = (
            resolve_definition(inputs, env)
            if len(inspect.signature(resolve_definition).parameters) >= 2
            else resolve_definition(inputs)
        )
        if workload_tag is not None:
            from ..intent_examples import load_intent_examples
            from .v2_program import resolve_variant_symbol

            examples = load_intent_examples(env)
            device = resolve_backend_device(env, backend, is_v2_exit=True)
            default_sym = getattr(defn, "name", None) or getattr(defn, "__name__", "")
            sym = resolve_variant_symbol(
                workload_tag, default_sym, case=case, env=env, device=device
            )
            if sym and sym != default_sym:
                defn = getattr(examples, sym)
        return prepare(defn, inputs, env, backend=backend)

    return {
        "intent-v2:" + backend: Implementation(
            "intent-v2:" + backend, partial(_prepare_exit, backend)
        )
        for backend in v2_exit_names()
    }
