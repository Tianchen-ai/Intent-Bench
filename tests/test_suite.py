from types import SimpleNamespace
from intent_bench.model import Environment, Measurement, Result
from intent_bench.results import read,save
from intent_bench import suites


def test_worker_timeout_keeps_buffered_output(tmp_path):
    import sys
    from intent_bench.execution import Workspace

    workspace = Workspace(Environment(), directory=tmp_path)
    log = tmp_path / "worker.log"
    code = workspace.run([sys.executable, "-c", "import time; print('entered compile'); time.sleep(30)"],
                         timeout=1, log=log)
    assert code == 124
    assert "entered compile" in log.read_text()
    assert "worker timed out" in log.read_text()

def test_worker_restores_candidate_after_python_launcher(tmp_path):
    import json
    import sys
    from intent_bench.execution import Workspace, _WORKER_ENTRY

    launcher = tmp_path / "launcher"
    launcher.write_text(
        'export INTENTDSL_LIBRARY=/installed/libintentdsl.so PYTHONPATH=/installed/site\n'
        'exec "$@"\n'
    )
    site = tmp_path / "candidate"
    package = site / "intent_bench"
    package.mkdir(parents=True)
    (package / "__init__.py").touch()
    (package / "worker.py").write_text(
        "import os, sys\n"
        "print(os.environ['INTENTDSL_LIBRARY'])\n"
        "print(os.environ['PYTHONPATH'])\n"
        "print(sys.argv[1])\n"
    )
    library = str(tmp_path / "candidate.so")
    workspace = Workspace(Environment(launcher=("sh", str(launcher))), directory=tmp_path)
    log = tmp_path / "worker.log"
    args = [sys.executable, "-c", _WORKER_ENTRY, json.dumps([[str(site)], library, "request.json"])]
    assert workspace.run(args, timeout=5, log=log) == 0
    assert log.read_text().splitlines()[-3:] == [
        library, f"{site}:/installed/site", "request.json",
    ]


def test_failed_rerun_does_not_reuse_a_previous_success(tmp_path,monkeypatch):
    from intent_bench.execution import Workspace
    item=dict(name='corpus/mojo/one',provider='mojo',kernel='one',family='custom',case='small',
              implementations=['intent-v2:mojo'])
    monkeypatch.setattr(suites,'workloads',lambda:{item['name']:SimpleNamespace(metadata=item)})
    monkeypatch.setattr(Workspace,'start',lambda *a,**k:SimpleNamespace(wait=lambda timeout:1))
    save([Result(item['name'],'custom','small',{},'intent-v2:mojo',status='passed')],tmp_path/'cases'/item['name'])
    args=SimpleNamespace(suite='cpu',output=tmp_path,samples=1,warmup=0,threads=1,cache='flush',seed=0,device='cpu',
        timing='auto',scope='prepared_call',intent_root=None,compiler=None,baseline=None,throughput=None,
        check_only=True,impl=None,option=[],resume=False,timeout=10,jobs=1,case=None)
    assert suites.run_suite(args,Environment(output_root=tmp_path),Measurement(enabled=False),())==1
    assert read(tmp_path)[0]['status']=='worker_failed'


def test_prune_old_runs_respects_limit_latest_and_active_locks(tmp_path, monkeypatch):
    import fcntl
    import os
    from intent_bench.output import prune_old_runs, update_latest_symlink

    root = tmp_path / "state"
    runs_dir = root / "runs"
    runs_dir.mkdir(parents=True)
    created = []
    for idx in range(5):
        r = runs_dir / f"20261201-12000{idx}-local-softmax-{idx:06x}"
        r.mkdir()
        (r / "results.json").write_text("[]", encoding="utf-8")
        ts = 1_700_000_000 + idx * 10
        os.utime(r, (ts, ts))
        created.append(r)

    # Point `latest` at the VERY OLDEST run (`created[0]`) — it must NEVER be deleted!
    update_latest_symlink(root, created[0])
    # Also hold a live flock on the second-oldest run (`created[1]`) — it must not be deleted either.
    lock_handle = (runs_dir / f".{created[1].name}.lock").open("a+")
    try:
        fcntl.flock(lock_handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        monkeypatch.setenv("INTENT_BENCH_MAX_RUNS", "3")
        removed = prune_old_runs(root)
        assert removed == 2
        surviving = sorted(p.name for p in runs_dir.iterdir() if p.is_dir())
        assert surviving == sorted([created[0].name, created[1].name, created[4].name])
        assert (root / "latest").resolve() == created[0].resolve()
    finally:
        lock_handle.close()


def test_prune_compile_cache_lru_and_active_cold_lock(tmp_path, monkeypatch):
    import fcntl
    import os
    from intent_bench.output import prune_compile_cache, touch_cache_dir

    croot = tmp_path / "cache"
    triton_a = croot / "local" / "triton" / "entry_a"
    intent_b = croot / "local" / "intent" / "weft" / "entry_b"
    cold_old = croot / "local" / "cold-old"
    cold_active = croot / "local" / "cold-active"
    for idx, d in enumerate((triton_a, intent_b, cold_old, cold_active)):
        d.mkdir(parents=True)
        (d / "blob.bin").write_bytes(b"x" * 1024)
        ts = 1_700_000_000 + idx * 10
        os.utime(d, (ts, ts))

    # Refresh `triton_a` so `intent_b` and `cold_old` become the oldest unlocked entries.
    touch_cache_dir(triton_a)
    # Lock `cold_active` with shared flock on `.active.lock` as `run_output` does.
    os.utime(cold_active, (1_600_000_000, 1_600_000_000))
    active_lock = (cold_active / ".active.lock").open("a+")
    try:
        fcntl.flock(active_lock, fcntl.LOCK_SH)
        monkeypatch.setenv("INTENT_BENCH_CACHE_MAX_SIZE", "2500B")
        evicted = prune_compile_cache(croot)
        assert evicted == 2
        assert triton_a.is_dir(), "touched entry_a must survive"
        assert cold_active.is_dir(), "actively locked cold dir must survive"
        assert not intent_b.exists(), "LRU intent entry_b must be evicted"
        assert not cold_old.exists(), "LRU cold_old dir must be evicted"
    finally:
        active_lock.close()
