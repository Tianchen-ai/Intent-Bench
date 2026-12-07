"""Local bounded-worker execution; remote SSH transport and cross-process RPC are removed."""
from dataclasses import replace
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import traceback



_NO_REMOTE_MSG = (
    "SSH remote execution has been removed; install Intent and Intent-Bench on the target machine "
    "and run intent-bench in-place"
)

# A device's Python launcher may set its own loader and module paths. Bind
# the request after the launcher has run and before importing the worker.
_WORKER_ENTRY = """\
import json, os, runpy, sys
paths, library, request = json.loads(sys.argv[1])
sys.path[:0] = paths
os.environ["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(
    path for path in paths + os.environ.get("PYTHONPATH", "").split(os.pathsep) if path
))
if library is not None:
    os.environ["INTENTDSL_LIBRARY"] = library
sys.argv = ["intent_bench.worker", request]
runpy.run_module("intent_bench.worker", run_name="__main__", alter_sys=True)
"""


class Workspace:
    def __init__(self, environment, *, directory=None):
        host = environment.host or environment.options.get("host")
        transport = environment.transport or "local"
        if transport != "local" or host or environment.remote_output_root:
            raise ValueError(_NO_REMOTE_MSG)
        self.transport = "local"
        self.python = environment.python or environment.options.get("python") or sys.executable
        self.launcher = tuple(environment.launcher)
        from .output import worker_root

        root = Path(directory) if directory is not None else worker_root()
        root.mkdir(parents=True, exist_ok=True)
        self.local = Path(tempfile.mkdtemp(prefix="run-", dir=root))

    def copy(self, files):
        for item in files:
            item = Path(item)
            if item.is_dir():
                shutil.copytree(item, self.local / item.name, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
            else:
                shutil.copy2(item, self.local / item.name)

    def stage(self):
        return str(self.local)

    def start(self, arguments, **kwargs):
        return subprocess.Popen([*self.launcher, *arguments], cwd=self.local, **kwargs)

    def fetch(self, name, destination):
        shutil.copytree(self.local / name, destination, dirs_exist_ok=True)

    def run(self, arguments, *, timeout, log, environment=None, cpu_affinity=None):
        """Bound the local worker process and its descendants."""
        preexec = None
        if cpu_affinity is not None and hasattr(os, "sched_setaffinity"):
            selected = {int(c) for c in cpu_affinity}
            if selected and selected.issubset(os.sched_getaffinity(0)):
                preexec = lambda: os.sched_setaffinity(0, selected)
        with Path(log).open("w") as stream:
            print(f"starting worker (timeout {timeout:g}s)", file=stream, flush=True)
            process = self.start(
                arguments,
                stdout=stream,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                env={**(os.environ if environment is None else environment), "PYTHONUNBUFFERED": "1"},
                **({"preexec_fn": preexec} if preexec is not None else {}),
            )
            try:
                return process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                print(f"worker timed out after {timeout:g}s", file=stream, flush=True)
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
                return 124

    def device(self, name):
        return name

    def close(self, *, keep_local=False):
        if not keep_local:
            shutil.rmtree(self.local, ignore_errors=True)


def dispatch_request(request):
    """Execute a request locally in a bounded worker subprocess."""
    from .model import Result
    from .output import cpu_thread_env_variables, output_root, run_output
    from .results import read, save
    from .service import RunOutcome

    environment = request.environment
    root = output_root(environment.output_root)
    temporary = root / "work" / "tmp"
    temporary.mkdir(parents=True, exist_ok=True)
    with run_output(environment, request.workload, request.output, execution=False) as output:
        workspace = None
        rows = []
        try:
            workspace = Workspace(environment, directory=root / "work")
            workload = request.workload
            filename, separator, symbol = workload.partition(":")
            if Path(filename).is_file():
                workspace.copy([Path(filename).resolve()])
                workload = "./" + Path(filename).name + (separator + symbol if separator else "")
            local_env = replace(
                environment,
                transport="local",
                host=None,
                python=None,
                output_root=output_root(environment.output_root),
            )
            location = workspace.stage()
            forwarded = replace(
                request,
                workload=workload,
                environment=local_env,
                output=Path(location) / "output",
            )
            payload = workspace.local / "request.json"
            payload.write_text(json.dumps(forwarded.record()))
            worker_env = {
                **os.environ,
                **cpu_thread_env_variables(local_env.device, local_env.threads),
                "PYTHONDONTWRITEBYTECODE": "1",
                "TMPDIR": str(temporary),
            }
            python_paths = list(dict.fromkeys([
                *(str(Path(path).resolve()) for path in
                  worker_env.get("PYTHONPATH", "").split(os.pathsep) if path),
                str(Path(__file__).resolve().parent.parent),
            ]))
            library = (environment.options.get("compilerinfra", {}).get("library")
                       or environment.compiler or worker_env.get("INTENTDSL_LIBRARY") or None)
            if library is not None:
                library = str(Path(library).expanduser().resolve())
            code = workspace.run(
                [workspace.python, "-c", _WORKER_ENTRY,
                 json.dumps([python_paths, library, str(payload)])],
                timeout=request.timeout,
                log=output / "worker.log",
                environment=worker_env,
                cpu_affinity=local_env.cpus,
            )
            try:
                workspace.fetch("output", output)
                rows = read(output)

                def relocate(value):
                    prefix = location + "/output/"
                    if isinstance(value, str) and value.startswith(prefix):
                        return str(output) + value[len(location + "/output") :]
                    if isinstance(value, list):
                        return [relocate(item) for item in value]
                    if isinstance(value, dict):
                        return {key: relocate(item) for key, item in value.items()}
                    return value

                rows = relocate(rows)
            except (FileNotFoundError, subprocess.CalledProcessError):
                rows = [
                    Result(
                        request.workload,
                        "requested",
                        case,
                        {},
                        name,
                        status="worker_failed",
                        stage="worker",
                        device=environment.device,
                        error=f"worker exit {code}; log: {output / 'worker.log'}",
                    )
                    for case in request.cases or ("load",)
                    for name in request.implementations
                ]
            for row in rows:
                if isinstance(row, dict):
                    if code and row.get("status") == "pending":
                        row["status"] = "worker_failed"
                        row["error"] = f"worker exit {code} during {row['stage']}; log: {output / 'worker.log'}"
                    row["device"] = workspace.device(row["device"])
                    row.setdefault("metadata", {}).update(
                        transport="local",
                        worker_log=str(output / "worker.log"),
                    )
            if code and not any(
                (r["status"] if isinstance(r, dict) else r.status)
                not in {"passed", "unchecked", "generated", "compiled", "executed"}
                for r in rows
            ):
                rows.append(
                    Result(
                        request.workload,
                        "requested",
                        "worker",
                        {},
                        "worker",
                        status="worker_failed",
                        stage="worker",
                        device=environment.device,
                        error=f"worker exit {code}; log: {output / 'worker.log'}",
                    )
                )
            if request.oracle_environment is not None and request.kind == "workload":
                from .oracle import validate_request

                rows = validate_request(request, output, rows)
            save(rows, output, command=request.record())
            return RunOutcome(rows, output)
        except Exception as error:
            rows = [
                Result(
                    request.workload,
                    "requested",
                    case,
                    {},
                    name,
                    status="worker_failed",
                    stage="transport",
                    device=environment.device,
                    error=str(error),
                    traceback=traceback.format_exc(),
                )
                for case in request.cases or ("load",)
                for name in request.implementations
            ]
            save(rows, output, command=request.record())
            return RunOutcome(rows, output)
        finally:
            if workspace is not None:
                try:
                    workspace.close()
                except Exception as error:
                    rows.append(
                        Result(
                            request.workload,
                            "requested",
                            "cleanup",
                            {},
                            "worker",
                            status="cleanup_failed",
                            stage="cleanup",
                            device=environment.device,
                            error=str(error),
                        )
                    )
                    save(rows, output, command=request.record())
