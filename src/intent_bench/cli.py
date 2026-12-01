"""Human entrypoints over the same request service used by Python and MCP."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

def _assignment(text):
    key, separator, value = text.partition("=")
    if not key or not separator:
        raise ValueError("expected NAME=JSON")
    return key, json.loads(value)

def main(argv=None):
    arguments = list(argv) if argv is not None else sys.argv[1:]
    if arguments[:2] == ["experiment","agent"]:
        from .agent import main as agent_main
        return agent_main(arguments[2:])
    if arguments[:2] == ["experiment","paper"]:
        from .experiment import paper
        return paper(arguments[2:])
    parser = argparse.ArgumentParser(prog="intent-bench")
    commands = parser.add_subparsers(dest="command",required=True)
    listing = commands.add_parser("list",help="Discover registered workloads, programs and environments")
    listing.add_argument("--kind",choices=("workloads","implementations","programs","suites","environments"),default="workloads")
    listing.add_argument("--json",action="store_true")
    describe = commands.add_parser("describe")
    describe.add_argument("workload")
    environment = commands.add_parser("env")
    environment.add_argument("action",choices=("list","show"))
    environment.add_argument("name",nargs="?")
    plugin = commands.add_parser("plugin")
    plugin.add_argument("--output",type=Path,required=True)
    comparison = commands.add_parser("compare")
    comparison.add_argument("before")
    comparison.add_argument("after")
    comparison.add_argument("--max-regression",type=float)
    report = commands.add_parser("report")
    report.add_argument("run")
    report.add_argument("--output",type=Path)
    sb_cmd = commands.add_parser("scoreboard",help="Maintain scoreboard summaries across README and site pages")
    sb_sub = sb_cmd.add_subparsers(dest="scoreboard_action",required=True)
    sb_sync = sb_sub.add_parser("sync-readme",help="Refresh or check marked scoreboard summary blocks from CSV")
    sb_sync.add_argument("--csv",type=Path,default=None,help="Scoreboard CSV (defaults to results/v0.6/v0.6-semantics.csv)")
    sb_sync.add_argument("--readme",type=Path,action="append",default=[],help="Target Markdown file(s) with SCOREBOARD markers")
    sb_sync.add_argument("--intent-root",type=Path,default=None,help="Sync all standard README and doc/ pages in an Intent checkout")
    sb_sync.add_argument("--bench-root",type=Path,default=None,help="Sync Intent-Bench README.md and README.en.md (auto-detected when in Bench checkout)")
    sb_sync.add_argument("--weft-root",type=Path,default=None,help="Optional triton-weft checkout root for --check legacy doc validation")
    sb_sync.add_argument("--md-link",default=None,help="Optional explicit scoreboard Markdown link override")
    sb_sync.add_argument("--csv-link",default=None,help="Optional explicit scoreboard CSV URL override")
    sb_sync.add_argument("--check",action="store_true",help="Fail with exit code 1 if any target file is out of sync")
    experiment = commands.add_parser("experiment",help="Explicit paper and Agent protocols")
    experiment.add_argument("protocol",choices=("agent","paper"))
    run = commands.add_parser("run")
    run.add_argument("workload",nargs="?")
    run.add_argument("--suite",choices=("gpu","cpu","rvv","mlu","all"))
    run.add_argument("--impl",action="append")
    run.add_argument("--baseline")
    run.add_argument("--case",action="append")
    run.add_argument("--param",action="append",default=[])
    run.add_argument("--check-only",action="store_true")
    run.add_argument("--oracle-env",help="Run the existing correctness oracle on transported actual inputs/results")
    run.add_argument("--jobs",type=int,default=1)
    run.add_argument("--samples",type=int)
    run.add_argument("--warmup",type=int)
    run.add_argument("--fresh-compile-cache",action="store_true", help="isolate each case and implementation in a new worker and compiler cache")
    run.add_argument("--cache",choices=("flush","warm"),default="flush")
    run.add_argument("--throughput",choices=("tflops","gbps"))
    run.add_argument("--timing",choices=("auto","host","cuda_event","cuda_graph","native"),default="auto")
    run.add_argument("--scope",choices=("operator","host_call"),default="operator")
    check = commands.add_parser("check")
    check.add_argument("--suite",choices=("mainline",),default="mainline")
    check.add_argument("--backend",required=True,help="An explicit provider registered by the installed Intent package")
    check.add_argument("--program",action="append")
    check.add_argument("--stage",choices=("source","native","run"),default="run")
    for command in (run,check):
        command.add_argument("--timeout",type=float,default=300)
        command.add_argument("--env")
        command.add_argument("--device")
        command.add_argument("--threads",type=int)
        command.add_argument("--seed",type=int,default=0)
        command.add_argument("--compiler")
        command.add_argument("--intent-root",type=Path,help="Verify an installed editable checkout; never modifies imports")
        command.add_argument("--option",action="append",default=[])
        command.add_argument("--output",type=Path)
        command.add_argument("--output-root",type=Path)
    args = parser.parse_args(arguments)
    from . import results
    if args.command == "plugin":
        from .plugins import export_plugin
        print(json.dumps(export_plugin(args.output),indent=2))
        return 0
    if args.command == "describe":
        from .discovery import describe_workload
        print(json.dumps(describe_workload(args.workload),indent=2))
        return 0
    if args.command == "env":
        from .environments import list_environments,load_environment,describe_environment
        if args.action == "show" and not args.name:
            parser.error("env show requires a name")
        value = list_environments() if args.action == "list" else describe_environment(load_environment(args.name))
        print(json.dumps(value,indent=2))
        return 0
    if args.command == "list":
        from .discovery import list_workloads,describe_implementation
        if args.kind == "workloads":
            value = list_workloads()
        elif args.kind == "implementations":
            value = [describe_implementation(name) for name in sorted({name for row in list_workloads() for name in row["implementations"]})]
        elif args.kind == "programs":
            from .workloads.author_inputs import PROGRAM_DESCRIPTIONS
            value = [{"name":name,"description":description} for name,description in PROGRAM_DESCRIPTIONS.items()]
        elif args.kind == "environments":
            from .environments import list_environments
            value = list_environments()
        else:
            from .suites import SUITES
            value = [{"name":name,"providers":sorted(providers)} for name,providers in SUITES.items()]
        print(json.dumps(value,indent=2) if args.json else "\n".join(str(row) for row in value))
        return 0
    if args.command == "compare":
        changes = results.compare(results.read(args.before),results.read(args.after))
        print(results.comparison_table(changes))
        return int(args.max_regression is not None and any(r["speedup"] is not None and 1/r["speedup"]>1+args.max_regression for r in changes))
    if args.command == "report":
        path = Path(args.run)
        output = args.output or (path/"report.html" if path.is_dir() else path.with_suffix(".html"))
        results.write_html(results.read(path),output,source=path/"results.json" if path.is_dir() else path)
        print(output.resolve())
        return 0
    if args.command == "scoreboard":
        from .doc_sync import (
            check_legacy_doc_phrases,
            default_bench_root,
            default_weft_root,
            sync_bench_readmes,
        )
        from .scoreboard import (
            DEFAULT_CSV_URL,
            INTENT_SCOREBOARD_TARGETS,
            default_scoreboard_csv_path,
            summarize_scoreboard_csv,
            sync_readme_scoreboard_blocks,
        )
        csv_path = args.csv or default_scoreboard_csv_path()
        csv_link = args.csv_link or DEFAULT_CSV_URL
        targets = list(args.readme)
        if args.intent_root is not None:
            for rel in INTENT_SCOREBOARD_TARGETS:
                cand = args.intent_root / rel
                if cand.is_file() and cand not in targets:
                    targets.append(cand)
        bench_root = args.bench_root
        if bench_root is None and not args.readme:
            bench_root = default_bench_root()
        if not targets and bench_root is None:
            parser.error("scoreboard sync-readme requires --readme, --intent-root, or --bench-root")
        if targets:
            out = sync_readme_scoreboard_blocks(
                csv_path,
                targets,
                md_link=args.md_link,
                csv_link=csv_link,
                check=args.check,
            )
        else:
            out = {
                "summary": summarize_scoreboard_csv(csv_path),
                "updated": [],
                "drifted": [],
                "ok": True,
            }
        if bench_root is not None:
            bench_res = sync_bench_readmes(csv_path, bench_root, csv_link=csv_link, check=args.check)
            out["updated"].extend(bench_res["updated"])
            out["drifted"].extend(bench_res["drifted"])
        if args.check:
            weft_root = args.weft_root or default_weft_root(args.intent_root, bench_root)
            legacy_violations = check_legacy_doc_phrases(
                intent_root=args.intent_root,
                bench_root=bench_root,
                weft_root=weft_root,
                extra_files=targets,
            )
            out["legacy_violations"] = legacy_violations
            out["ok"] = not out["drifted"] and not legacy_violations
        else:
            out["ok"] = not out["drifted"]
        print(json.dumps(out,indent=2,ensure_ascii=False))
        return 0 if out["ok"] else 1
    from .environments import load_environment
    env = load_environment(args.env,device=args.device,threads=args.threads,compiler=args.compiler,
                           intent_root=args.intent_root,output_root=args.output_root,
                           options=dict(_assignment(item) for item in args.option))
    from .request import RunRequest
    from .service import run as execute
    from .model import Measurement
    if args.command == "check":
        from .workloads.author_inputs import PROGRAM_DESCRIPTIONS
        names = args.program or tuple(PROGRAM_DESCRIPTIONS)
        if set(names)-PROGRAM_DESCRIPTIONS.keys():
            parser.error("unknown program")
        code = 0
        for name in names:
            output = args.output/name if args.output else None
            outcome = execute(RunRequest(f"mainline/{args.backend}/{name}",("intent-v2:"+args.backend,),
                environment=env,measurement=Measurement(enabled=False),output=output,seed=args.seed,
                kind="program",stage=args.stage,timeout=args.timeout))
            print(results.table(outcome.results),flush=True)
            print(f"Results: {outcome.directory}")
            code |= outcome.exit_code
        return code
    selected = tuple(name for group in args.impl or () for name in group.split(","))
    settings = Measurement(method=args.timing,samples=args.samples,warmup=args.warmup,scope=args.scope,
                           enabled=not args.check_only,cache=args.cache,fresh_compile_cache=args.fresh_compile_cache,throughput=args.throughput)
    oracle_env = load_environment(args.oracle_env) if args.oracle_env else None
    if args.suite:
        if args.workload:
            parser.error("choose a workload or a suite")
        if args.jobs != 1 and not args.check_only:
            parser.error("performance runs are serial")
        from .suites import run_suite
        return run_suite(args,env,settings,selected,oracle_environment=oracle_env)
    if not args.workload or not selected:
        parser.error("run requires a workload and explicit --impl")
    outcome = execute(RunRequest(args.workload,selected,env,settings,args.baseline,
        tuple(args.case or ()),dict(_assignment(item) for item in args.param),args.seed,args.output,
        timeout=args.timeout,oracle_environment=oracle_env))
    print(results.table(outcome.results))
    print(f"Results: {outcome.directory}")
    return outcome.exit_code

if __name__ == "__main__":
    raise SystemExit(main())
