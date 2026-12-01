"""Configured output root for runs, latest symlink and workers, plus XDG compile caches."""
from contextlib import contextmanager
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import re
import secrets
import shutil


def default_output_root() -> Path:
    state_home = os.environ.get("XDG_STATE_HOME", "").strip()
    base = Path(state_home).expanduser() if state_home else (Path.home() / ".local" / "state")
    return base / "intent-bench"


def default_cache_root() -> Path:
    cache_home = os.environ.get("XDG_CACHE_HOME", "").strip()
    base = Path(cache_home).expanduser() if cache_home else (Path.home() / ".cache")
    return base / "intent-bench"


def cache_root(explicit=None) -> Path:
    selected = explicit or os.environ.get("INTENT_BENCH_CACHE_ROOT")
    if selected is None:
        config = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "intent-bench/config.json"
        if config.is_file():
            selected = json.loads(config.read_text()).get("cache_root")
    if not selected:
        selected = default_cache_root()
    return Path(selected).expanduser().absolute()


def output_root(explicit=None):
    selected = explicit or os.environ.get("INTENT_BENCH_OUTPUT_ROOT")
    if selected is None:
        config = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "intent-bench/config.json"
        if config.is_file():
            selected = json.loads(config.read_text()).get("output_root")
    if not selected:
        selected = default_output_root()
    # Keep the configured spelling through symlinks. Expanding a storage mount
    # can exceed AF_UNIX's path limit in provider multiprocessing workers.
    return Path(selected).expanduser().absolute()


def component(value):
    # Human-readable paths, never fingerprints. Workload slashes remain hierarchy.
    return "/".join(re.sub(r"[^a-zA-Z0-9_.-]+", "_", p) or "item"
                    for p in str(value).split("/") if p not in {"", ".", ".."})


def _slug(value) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_.-]+", "-", str(value)).strip("-._")
    return (cleaned or "run")[:48]


def update_latest_symlink(root: Path, run_dir: Path) -> Path:
    """Atomically point `<root>/latest` at `run_dir` without deleting prior runs."""
    root.mkdir(parents=True, exist_ok=True)
    latest = root / "latest"
    try:
        target = run_dir.relative_to(root)
    except ValueError:
        target = run_dir
    if latest.exists() and not latest.is_symlink() and latest.is_dir():
        runs_dir = root / "runs"
        runs_dir.mkdir(parents=True, exist_ok=True)
        preserved = runs_dir / f"legacy-latest-{datetime.now().strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(3)}"
        latest.rename(preserved)
    tmp_link = root / f".latest.{os.getpid()}.{secrets.token_hex(4)}"
    os.symlink(target, tmp_link)
    try:
        os.replace(tmp_link, latest)
    except BaseException:
        tmp_link.unlink(missing_ok=True)
        raise
    return latest


def allocate_run_dir(root: Path, environment, workload) -> Path:
    runs_dir = root / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    env_tag = _slug(getattr(environment, "name", None) or getattr(environment, "device", "local"))
    wl_tag = _slug(str(workload).split(":", 1)[0])
    while True:
        run_id = f"{stamp}-{env_tag}-{wl_tag}-{secrets.token_hex(3)}"
        candidate = runs_dir / run_id
        try:
            candidate.mkdir(parents=False, exist_ok=False)
            break
        except FileExistsError:
            continue
    update_latest_symlink(root, candidate)
    return candidate


def destination(environment, workload, explicit=None):
    if explicit is not None:
        return Path(explicit).expanduser().absolute()
    root = output_root(environment.output_root)
    return allocate_run_dir(root, environment, workload)


CPU_THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "INTENT_CPU_THREADS",
)


def cpu_thread_env_variables(device: str | None, threads: int | None) -> dict[str, str]:
    if (device or "cpu") not in {"cpu", "auto"}:
        return {}
    count = str(max(1, int(threads or 1)))
    return {name: count for name in CPU_THREAD_ENV_VARS}


def toolchain_env_variables(environment) -> dict[str, str]:
    variables: dict[str, str] = {}
    opts = environment.options
    intent_opts = opts.get("intent", {}) if isinstance(opts.get("intent"), dict) else {}
    mojo_bin = opts.get("mojo") or (intent_opts.get("mojo", {}) or {}).get("compiler")
    if mojo_bin:
        variables["INTENT_MOJO"] = str(mojo_bin)
        variables["INTENT_BENCH_MOJO"] = str(mojo_bin)
    dnnl = opts.get("dnnl_prefix") or (intent_opts.get("mojo", {}) or {}).get("dnnl_prefix")
    if dnnl:
        variables["ONEDNN_ROOT"] = str(dnnl)
    neuware = opts.get("neuware") or (intent_opts.get("bangc", {}) or {}).get("neuware")
    if neuware:
        variables["NEUWARE_HOME"] = str(neuware)
    for option, names in (
        ("weft_compiler", ("INTENT_WEFT_COMPILER", "WEFT_COMPILER")),
        ("weft_source", ("WEFT_SOURCE_DIR",)),
        ("triton_ptxas", ("TRITON_PTXAS_PATH",)),
        ("triton_ptxas_blackwell", ("TRITON_PTXAS_BLACKWELL_PATH",)),
        ("nvcc", ("CUDACXX",)),
        ("cncc", ("INTENT_BANGC_CNCC",)),
    ):
        if option in opts:
            for name in names:
                variables[name] = str(opts[option])
    variables.update(cpu_thread_env_variables(environment.device, environment.threads))
    return variables


def worker_root():
    selected = os.environ.get("INTENT_BENCH_RUN_DIR")
    if not selected:
        raise RuntimeError("worker preparation requires the Bench run service")
    return output_root()/"work"


@contextmanager
def apply_toolchain_env(environment):
    variables = toolchain_env_variables(environment)
    previous = {key: os.environ.get(key) for key in variables}
    os.environ.update(variables)
    try:
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


@contextmanager
def run_output(environment, workload, explicit=None, *, execution=True):
    root = output_root(environment.output_root)
    directory = destination(environment, workload, explicit)
    directory.mkdir(parents=True, exist_ok=True)
    lock_path = directory.parent/("."+directory.name+".lock")
    with lock_path.open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"another Bench run owns {directory}") from None
        # A failed or interrupted run must never expose the previous success.
        for filename in ("results.json", "results.csv", "report.html", "command.json", "worker.log"):
            (directory/filename).unlink(missing_ok=True)
        # Only invocation-owned diagnostics live here; compiled libraries and shared caches do not.
        if (directory/"artifacts").exists():
            shutil.rmtree(directory/"artifacts")
        if not execution:
            try:
                yield directory
            finally:
                if explicit is None:
                    update_latest_symlink(root, directory)
            return
        cache = cache_root() / component(environment.name)
        if environment.options.get("fresh_compile_cache"):
            import tempfile
            cache.mkdir(parents=True, exist_ok=True)
            cache = Path(tempfile.mkdtemp(dir=cache, prefix="cold-"))
        variables = {
            "INTENT_BENCH_OUTPUT_ROOT": str(root), "INTENT_BENCH_RUN_DIR": str(directory),
            "INTENT_CACHE_DIR": str(cache/"intent"), "XDG_CACHE_HOME": str(cache/"xdg"),
            "TRITON_CACHE_DIR": str(cache/"triton"), "CUDA_CACHE_PATH": str(cache/"cuda"), "CUDA_TILE_CACHE_DIR":str(cache/"cutile"),
            "TORCHINDUCTOR_CACHE_DIR": str(cache/"inductor"),
            "TORCH_COMPILE_DEBUG_DIR": str(root/"work"/"inductor-debug"),
            "TMPDIR": str(root/"work"/"tmp"), "PYTHONDONTWRITEBYTECODE": "1",
        }
        Path(variables["TMPDIR"]).mkdir(parents=True, exist_ok=True)
        variables.update(toolchain_env_variables(environment))
        previous = {key: os.environ.get(key) for key in variables}
        os.environ.update(variables)
        import tempfile
        prior_tempdir, tempfile.tempdir = tempfile.tempdir, variables["TMPDIR"]
        try:
            yield directory
        finally:
            if explicit is None:
                update_latest_symlink(root, directory)
            tempfile.tempdir = prior_tempdir
            for key, value in previous.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
