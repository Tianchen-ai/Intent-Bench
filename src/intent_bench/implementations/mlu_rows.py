"""MLU V2 DSA staging ablation competitors (direct vs double-buffer)."""

from copy import deepcopy
from functools import partial
import numpy as np
from ..model import EnvironmentUnavailable, Implementation

NAMES = (
    "intent-v2:bangc-direct",
    "intent-v2:bangc-double",
)


def register(name):
    return {k: Implementation(k, partial(prepare, name, k)) for k in NAMES}


def prepare(name, impl, case, inputs, env):
    if not env.device.startswith("mlu"):
        raise EnvironmentUnavailable(f"{impl} requires a local MLU")
    import torch
    import torch_mlu  # noqa: F401

    args = tuple(
        torch.from_numpy(v).to(env.device) if isinstance(v, np.ndarray) else v
        for v in inputs
    )
    from ..intent_examples import load_intent_examples
    from .v2_program import bind_definition

    examples = load_intent_examples(env)
    fn = (
        (examples.softmax if inputs[0].dtype == np.float16 else examples.softmax_f32)
        if name == "softmax"
        else examples.rms_norm
    )
    spec = env.options.get("compilerinfra", {})
    cfg = spec.get("configuration")
    if impl.endswith(("-direct", "-double")):
        mode = "direct" if impl.endswith("-direct") else "double-buffer"
        cfg = deepcopy(spec.get("configuration") or {})
        cfg.setdefault("nodes", {}).setdefault("dsa", {}).setdefault(
            "decisions", {}
        )["levels/storage/dsa::supply"] = {
            "strategies": ["levels/storage/dsa::" + mode],
            "realizer": "levels/storage/dsa::stage-transfers",
        }
    prepared = bind_definition(fn, "bangc", args, env, env.device, configuration=cfg)
    orig_res = prepared.result
    prepared.result = lambda: orig_res().detach().cpu().numpy()
    return prepared
