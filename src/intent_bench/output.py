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


DEFAULT_CACHE_MAX_BYTES = 8 * 1024**3
DEFAULT_MAX_RUNS = 50

_SIZE_UNITS = {
    "": 1,
    "b": 1,
    "k": 1024,
    "kb": 1024,
    "kib": 1024,
    "m": 1024**2,
    "mb": 1024**2,
    "mib": 1024**2,
    "g": 1024**3,
    "gb": 1024**3,
    "gib": 1024**3,
    "t": 1024**4,
    "tb": 1024**4,
    "tib": 1024**4,
}
_SIZE_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([a-zA-Z]*)\s*$")
_KNOWN_CACHE_BUCKETS = frozenset({"intent", "triton", "cuda", "cutile", "inductor", "xdg"})


def _read_config() -> dict:
    config = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "intent-bench/config.json"
    if config.is_file():
        data = json.loads(config.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return data
    return {}


def parse_byte_size(raw: str | int | None, default: int | None) -> int | None:
    if raw is None:
        return default
    if isinstance(raw, int):
        return None if raw <= 0 else raw
    text = str(raw).strip()
    if not text:
        return default
    if text.lower() in {"0", "-1", "none", "off", "false", "unlimited", "inf"}:
        return None
    match = _SIZE_RE.match(text)
    if not match:
        raise ValueError(f"invalid cache size specification: {raw!r}")
    amount = float(match.group(1))
    unit = match.group(2).lower()
    if unit not in _SIZE_UNITS:
        raise ValueError(f"unsupported byte size unit in {raw!r}")
    limit = int(amount * _SIZE_UNITS[unit])
    return None if limit <= 0 else limit


def _parse_count(raw: str | int | None, default: int | None) -> int | None:
    if raw is None:
        return default
    if isinstance(raw, int):
        return None if raw <= 0 else raw
    text = str(raw).strip()
    if not text:
        return default
    if text.lower() in {"0", "-1", "none", "off", "false", "unlimited", "inf"}:
        return None
    limit = int(text)
    return None if limit <= 0 else limit


def configured_cache_max_bytes() -> int | None:
    raw = os.environ.get("INTENT_BENCH_CACHE_MAX_SIZE")
    if raw is None or not raw.strip():
        raw = os.environ.get("INTENT_BENCH_CACHE_MAX_BYTES")
    if raw is None or not str(raw).strip():
        raw = _read_config().get("cache_max_size")
    return parse_byte_size(raw, DEFAULT_CACHE_MAX_BYTES)


def configured_max_runs() -> int | None:
    raw = os.environ.get("INTENT_BENCH_MAX_RUNS")
    if raw is None or not str(raw).strip():
        raw = _read_config().get("max_runs")
    return _parse_count(raw, DEFAULT_MAX_RUNS)


def touch_cache_dir(path: str | os.PathLike) -> None:
    try:
        os.utime(path, None)
    except OSError:
        pass


def _tree_bytes_and_mtime(path: Path) -> tuple[int, int]:
    try:
        st = path.stat(follow_symlinks=False)
    except OSError:
        return 0, 0
    if not path.is_dir():
        return st.st_size, st.st_mtime_ns
    total = 0
    newest = st.st_mtime_ns
    try:
        with os.scandir(path) as it:
            for item in it:
                if item.name.startswith(("tmp.", ".evict.")):
                    continue
                try:
                    if item.is_dir(follow_symlinks=False):
                        sub_bytes, sub_mtime = _tree_bytes_and_mtime(Path(item.path))
                        total += sub_bytes
                        if sub_mtime > newest:
                            newest = sub_mtime
                    elif item.is_file(follow_symlinks=False):
                        fst = item.stat(follow_symlinks=False)
                        total += fst.st_size
                except OSError:
                    continue
    except OSError:
        return 0, newest
    return total, st.st_mtime_ns


def _evict_path(target: Path, lock_path: Path | None = None) -> bool:
    lock_handle = None
    try:
        if lock_path is not None and lock_path.exists():
            lock_handle = lock_path.open("a+")
            try:
                fcntl.flock(lock_handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return False
        if target.is_dir() and not target.is_symlink():
            active_lock = target / ".active.lock"
            if active_lock.exists():
                with active_lock.open("a+") as ah:
                    try:
                        fcntl.flock(ah, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        return False
            evict_dir = target.parent / f".evict.{os.getpid()}.{secrets.token_hex(4)}"
            try:
                os.replace(target, evict_dir)
            except OSError:
                return False
            shutil.rmtree(evict_dir, ignore_errors=True)
        else:
            try:
                target.unlink()
            except OSError:
                return False
        if lock_handle is not None and lock_path is not None:
            lock_path.unlink(missing_ok=True)
        return True
    finally:
        if lock_handle is not None:
            lock_handle.close()


def _collect_bucket_entries(bucket_dir: Path, depth: int, candidates: list, excluded: set[Path]) -> int:
    total = 0
    try:
        items = list(bucket_dir.iterdir())
    except OSError:
        return 0
    for item in items:
        name = item.name
        if name.startswith(".evict."):
            shutil.rmtree(item, ignore_errors=True)
            continue
        if name.startswith((".", "tmp.")) or name.endswith(".lock"):
            continue
        if depth > 1 and item.is_dir() and not item.is_symlink():
            total += _collect_bucket_entries(item, depth - 1, candidates, excluded)
            continue
        size, mtime_ns = _tree_bytes_and_mtime(item)
        if size <= 0:
            continue
        total += size
        try:
            resolved = item.resolve()
        except OSError:
            resolved = item
        if item in excluded or resolved in excluded:
            continue
        candidates.append((mtime_ns, str(item), item, size, bucket_dir / f"{name}.lock"))
    return total


def _walk_cache_scope(scope_dir: Path, candidates: list, excluded: set[Path]) -> int:
    total = 0
    try:
        children = list(scope_dir.iterdir())
    except OSError:
        return 0
    has_bucket = any(
        c.is_dir() and (c.name in _KNOWN_CACHE_BUCKETS or c.name.startswith("cold-"))
        for c in children
    )
    for child in children:
        name = child.name
        if name.startswith(".evict."):
            shutil.rmtree(child, ignore_errors=True)
            continue
        if name.startswith((".", "tmp.")) or name.endswith(".lock"):
            continue
        if not child.is_dir() or child.is_symlink():
            size, mtime_ns = _tree_bytes_and_mtime(child)
            if size > 0:
                total += size
                if child not in excluded:
                    candidates.append((mtime_ns, str(child), child, size, None))
            continue
        if name.startswith("cold-"):
            size, mtime_ns = _tree_bytes_and_mtime(child)
            if size > 0:
                total += size
                try:
                    resolved = child.resolve()
                except OSError:
                    resolved = child
                if child not in excluded and resolved not in excluded:
                    candidates.append((mtime_ns, str(child), child, size, None))
            continue
        if name in {"intent", "xdg"}:
            total += _collect_bucket_entries(child, 2, candidates, excluded)
        elif name in _KNOWN_CACHE_BUCKETS:
            total += _collect_bucket_entries(child, 1, candidates, excluded)
        elif has_bucket:
            total += _walk_cache_scope(child, candidates, excluded)
        else:
            # Generic environment hierarchy (e.g. <root>/<env>/...) or direct cache entries.
            try:
                grandchildren = list(child.iterdir())
            except OSError:
                continue
            if any(
                gc.is_dir() and (gc.name in _KNOWN_CACHE_BUCKETS or gc.name.startswith("cold-"))
                for gc in grandchildren
            ):
                total += _walk_cache_scope(child, candidates, excluded)
            else:
                size, mtime_ns = _tree_bytes_and_mtime(child)
                if size > 0:
                    total += size
                    try:
                        resolved = child.resolve()
                    except OSError:
                        resolved = child
                    if child not in excluded and resolved not in excluded:
                        candidates.append(
                            (mtime_ns, str(child), child, size, scope_dir / f"{name}.lock")
                        )
    return total


def prune_compile_cache(
    root: str | os.PathLike | None = None,
    *,
    max_bytes: str | int | None = None,
    active_dirs=(),
) -> int:
    """Evict least-recently-used entries under Bench compile cache until <= `max_bytes`."""
    limit = (
        parse_byte_size(max_bytes, None)
        if max_bytes is not None
        else configured_cache_max_bytes()
    )
    if limit is None:
        return 0
    base = Path(root).expanduser().absolute() if root is not None else cache_root()
    if not base.is_dir():
        return 0

    excluded: set[Path] = set()
    for p in active_dirs:
        path_obj = Path(p)
        excluded.add(path_obj)
        try:
            excluded.add(path_obj.resolve())
        except OSError:
            pass

    gc_lock = base / ".gc.lock"
    try:
        lock_file = gc_lock.open("a+")
    except OSError:
        return 0
    with lock_file:
        try:
            fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return 0
        candidates: list[tuple[int, str, Path, int, Path | None]] = []
        total_bytes = _walk_cache_scope(base, candidates, excluded)
        if total_bytes <= limit:
            return 0
        candidates.sort(key=lambda item: (item[0], item[1]))
        evicted = 0
        for _, _, target, size, lock_path in candidates:
            if total_bytes <= limit:
                break
            if _evict_path(target, lock_path):
                total_bytes -= size
                evicted += 1
        return evicted


def prune_old_runs(
    root: str | os.PathLike | None = None,
    *,
    max_runs: str | int | None = None,
    preserve=(),
) -> int:
    """Retain at most `max_runs` directories in `<root>/runs`, never deleting `latest`."""
    limit = (
        _parse_count(max_runs, None)
        if max_runs is not None
        else configured_max_runs()
    )
    if limit is None:
        return 0
    base = Path(root).expanduser().absolute() if root is not None else output_root()
    runs_dir = base / "runs"
    if not runs_dir.is_dir():
        return 0

    protected: set[Path] = set()
    latest = base / "latest"
    if latest.is_symlink():
        try:
            raw_target = Path(os.readlink(latest))
            target_path = raw_target if raw_target.is_absolute() else (base / raw_target)
            protected.add(target_path)
            protected.add(runs_dir / target_path.name)
            protected.add(target_path.resolve())
        except OSError:
            pass
    elif latest.exists():
        try:
            protected.add(latest.resolve())
        except OSError:
            pass
    for p in preserve:
        path_obj = Path(p)
        protected.add(path_obj)
        try:
            protected.add(path_obj.resolve())
        except OSError:
            pass

    gc_lock = runs_dir / ".gc.lock"
    try:
        lock_file = gc_lock.open("a+")
    except OSError:
        return 0
    with lock_file:
        try:
            fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return 0
        all_runs: list[tuple[int, str, Path]] = []
        try:
            entries = list(runs_dir.iterdir())
        except OSError:
            return 0
        for entry in entries:
            name = entry.name
            if name.startswith(".evict."):
                shutil.rmtree(entry, ignore_errors=True)
                continue
            if name.startswith(".") or entry.is_symlink() or not entry.is_dir():
                continue
            try:
                st = entry.stat(follow_symlinks=False)
            except OSError:
                continue
            all_runs.append((st.st_mtime_ns, name, entry))

        if len(all_runs) <= limit:
            return 0

        to_remove = len(all_runs) - limit
        all_runs.sort(key=lambda item: (item[0], item[1]))
        removed = 0
        for _, name, entry in all_runs:
            if removed >= to_remove:
                break
            try:
                resolved = entry.resolve()
            except OSError:
                resolved = entry
            if entry in protected or resolved in protected:
                continue
            run_lock = runs_dir / f".{name}.lock"
            if _evict_path(entry, run_lock):
                removed += 1
        return removed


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
        selected = _read_config().get("cache_root")
    if not selected:
        selected = default_cache_root()
    return Path(selected).expanduser().absolute()


def output_root(explicit=None):
    selected = explicit or os.environ.get("INTENT_BENCH_OUTPUT_ROOT")
    if selected is None:
        selected = _read_config().get("output_root")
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
    prune_old_runs(root, preserve=(candidate,))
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
                    prune_old_runs(root, preserve=(directory,))
            return
        cache_base = cache_root()
        cache = cache_base / component(environment.name)
        fresh_cache = bool(environment.options.get("fresh_compile_cache"))
        active_cache_lock = None
        if fresh_cache:
            import tempfile
            cache.mkdir(parents=True, exist_ok=True)
            cache = Path(tempfile.mkdtemp(dir=cache, prefix="cold-"))
            active_cache_lock = (cache / ".active.lock").open("a+")
            fcntl.flock(active_cache_lock, fcntl.LOCK_SH)
        else:
            cache.mkdir(parents=True, exist_ok=True)
            touch_cache_dir(cache)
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
            if active_cache_lock is not None:
                active_cache_lock.close()
            if explicit is None:
                update_latest_symlink(root, directory)
                prune_old_runs(root, preserve=(directory,))
            prune_compile_cache(cache_base)
            tempfile.tempdir = prior_tempdir
            for key, value in previous.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
