"""Suites select registered requests; they do not own an execution path."""
from .exits import product_exits
from .output import destination
from .registry import workloads
from .request import RunRequest
from .results import save
from .service import run


def _build_suites(environment=None):
    exits = product_exits(environment)
    groups: dict[str, set[str]] = {
        "cpu": {"mojo", "weft"},
        "gpu": {"triton", "cutile"},
        "mlu": {"bangc"},
    }
    all_exits: set[str] = set().union(*groups.values())
    for name, spec in exits.items():
        all_exits.add(name)
        suite_key = "gpu" if spec.device_kind == "cuda" else spec.device_kind
        groups.setdefault(suite_key, set()).add(name)
    groups["all"] = all_exits
    return groups


def run_suite(args,environment,measurement,implementations,*,oracle_environment=None):
    if args.jobs != 1:
        raise ValueError("suite requests use serial device ownership; --jobs must be 1")
    providers = _build_suites(environment)[args.suite]
    prefixes = ("intent-v2",)
    target_names = {prefix + ":" + p for prefix in prefixes for p in providers}
    selected = [entry.metadata for entry in workloads().values()
                if any(t in entry.metadata["implementations"] for t in target_names)]
    root = destination(environment,"suites/"+args.suite,args.output)
    rows = []
    for index,item in enumerate(selected):
        participants = implementations or tuple(name for name in item["implementations"]
                                                if name in target_names)
        outcome = run(RunRequest(item["name"],participants,environment,measurement,args.baseline,
            tuple(args.case or ()),{},args.seed,root/"cases"/item["name"],timeout=args.timeout,
            oracle_environment=oracle_environment))
        rows.extend(outcome.results)
        save(rows,root,command={"suite":args.suite})
        print(f"{index+1}/{len(selected)} {item['name']}",flush=True)
    return int(any((r.status if hasattr(r,"status") else r["status"]) not in {"passed","unchecked"} for r in rows))
