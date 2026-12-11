import json
import sys
import numpy as np
import pytest
from intent_bench import (Case, Environment, ExpressionGap, Implementation, Measurement,
                         PreparedCall, Workload, callable_implementation)
from intent_bench.engine import benchmark
from intent_bench.loading import load
from intent_bench.results import compare, read, save
from intent_bench.trees import clone


@pytest.fixture(autouse=True)
def output_directory(tmp_path, monkeypatch):
    monkeypatch.setenv("INTENT_BENCH_OUTPUT_ROOT", str(tmp_path))


def test_custom_mutation_and_repeated_measurements(tmp_path):
    bench=load("examples/custom.py:bench")
    rows=benchmark(bench,measurement=Measurement(scope="host_call",samples=4,warmup=2))
    assert all(r.correctness=="passed" and len(r.samples_ms)==4 for r in rows)
    path=save(rows,tmp_path)
    assert len(read(path))==2
    assert "mutable_normalize" in (path/"report.html").read_text()


def test_aliases_survive_input_copy():
    owner=np.arange(32,dtype=np.float32).reshape(4,8)
    a,b,c=clone((owner,owner[:,::2],owner[:,::-1]))
    b[1,2]=101
    assert a[1,4]==101 and c[1,3]==101
    assert owner[1,4]!=101


@pytest.mark.parametrize(("dtype_name", "precision", "subnormal"), [
    ("bfloat16", 8, 2.0 ** -133),
    ("float16", 11, 2.0 ** -24),
])
def test_author_round_feeds_rounded_bits_into_fp64_arithmetic(dtype_name, precision, subnormal):
    torch = pytest.importorskip("torch")
    from compilerinfra_bench import fp64_execution
    from intent_bench.oracle import author_round

    dtype = getattr(torch, dtype_name)
    values = torch.tensor(
        [1.0 + 2.0 ** -precision, 1.0 + 2.0 ** -precision + 2.0 ** -25, subnormal],
        dtype=torch.float64,
    )
    with fp64_execution():
        widened = author_round(values, dtype).float()
        result = widened * 2.0
    assert result.dtype == torch.float64
    assert result.tolist() == [2.0, 2.0 + 2.0 ** (2 - precision), 2.0 * subnormal]


def test_n_way_oracle_is_not_baseline():
    impls={name:callable_implementation(name,fn) for name,fn in {
        "good":lambda x:x+1,"also_good":lambda x:1+x,"wrong":lambda x:x+2}.items()}
    bench=Workload("add",[Case("one")],lambda c,s:(np.ones(4),),impls,oracle=lambda c,a:a[0]+1)
    rows=benchmark(bench,baseline="good",measurement=Measurement(scope="host_call",samples=2,warmup=0))
    assert rows[0].speedup==1 and rows[1].speedup>0
    assert rows[2].status=="numerical_failed" and rows[2].speedup is None and rows[2].median_ms>0


def test_expression_gap_does_not_remove_workload():
    def missing(*args):raise ExpressionGap("no packed-value expression yet")
    bench=Workload("packed",[Case("q4")],lambda c,s:(),{"intent":Implementation("intent",missing)})
    row,=benchmark(bench)
    assert row.status=="expression_gap" and "packed-value" in row.error


def test_cross_scope_comparison_not_merged(tmp_path):
    bench=load("examples/custom.py:bench")
    rows=benchmark(bench,measurement=Measurement(scope="host_call",samples=1,warmup=0))
    left=read(save(rows,tmp_path/"a"))
    right=json.loads(json.dumps(left));right[0]["scope"]="operator"
    changes=compare(left,right)
    assert sum(r["change"]=="removed" for r in changes)==1
    assert sum(r["change"]=="added" for r in changes)==1


def test_gpu_graph_refuses_to_change_device_or_timing_method():
    from compilerinfra_bench import measure_call
    call=PreparedCall(lambda:None,lambda:None,reset=lambda:None,device="cpu")
    import pytest
    with pytest.raises(ValueError,match="requires a CUDA"):
        measure_call(call,Measurement("cuda_graph",1,0))


def test_short_graph_batches_only_replayable_warm_calls(monkeypatch):
    from intent_bench import engine

    class Adapter:
        def timer_floor_us(self, device, method):
            return 0.5

    launches = []
    call = PreparedCall(lambda: launches.append(1), lambda: None, reset=lambda: None,
                        device="cuda:0")
    monkeypatch.setattr(engine, "find_device_adapter", lambda _: Adapter())

    def measure(prepared, settings):
        launches.clear()
        prepared.launch()
        return [len(launches) * 0.010] * settings.samples, "cuda_graph"

    monkeypatch.setattr(engine, "measure_call", measure)
    settings = Measurement(method="cuda_graph", samples=3, warmup=0, cache="warm")
    assert engine._batch_short_cuda_graph(call, settings) is settings
    call.replayable = True
    timed = engine._batch_short_cuda_graph(call, settings)
    assert timed.method == "native"
    assert call.native_measure(timed) == [0.010] * settings.samples
    assert len(launches) == 32
    assert call.metadata["timer_floor_us"] == 0.5 / len(launches)


def test_check_only_does_not_call_a_timer():
    def prepare(case,args,env):
        def timer(settings):raise AssertionError('timer must not run')
        return PreparedCall(lambda:None,lambda:np.ones(1),native_measure=timer)
    bench=Workload('check',[Case('one')],lambda c,s:(),{'native':Implementation('native',prepare)},oracle=lambda c,a:np.ones(1))
    row,=benchmark(bench,measurement=Measurement(enabled=False))
    assert row.status=='passed' and row.median_ms is None and row.samples_ms==[]


def test_reference_failure_does_not_prevent_independent_candidate_measurement():
    def oracle(case,args):raise RuntimeError('reference dependency unavailable')
    bench=Workload('independent',[Case('one')],lambda c,s:(np.ones(1),),
                   {'candidate':callable_implementation('candidate',lambda x:x+1)},oracle=oracle)
    row,=benchmark(bench,measurement=Measurement(scope="host_call",samples=1,warmup=0))
    assert row.status=='reference_failed' and row.median_ms>0 and row.speedup is None


def test_host_scope_uses_the_host_entry():
    calls=[]
    def prepare(case,args,env):
        return PreparedCall(lambda:calls.append('prepared'),lambda:np.ones(1),
                            host_run=lambda:calls.append('host'))
    bench=Workload('host',[Case('one')],lambda c,s:(),{'impl':Implementation('impl',prepare)},oracle=lambda c,a:np.ones(1))
    row,=benchmark(bench,measurement=Measurement(samples=2,warmup=0,scope='host_call'))
    assert row.status=='passed' and row.method=='host' and calls==['host']*3


def test_latency_comparison_uses_dispersion_within_and_between_rounds():
    from compilerinfra_bench import compare_latency

    assert compare_latency([([10] * 5, [12] * 5)]).classification == "faster"
    assert compare_latency([([8, 9, 10, 13, 16], [12] * 5)]).classification == "tie"
    assert compare_latency([([9] * 5, [10] * 5), ([12] * 5, [10] * 5)]).classification == "tie"
    assert compare_latency([([13] * 5, [10] * 5)]).classification == "slower"
    assert compare_latency([([6] * 5, [8] * 5)], short_limit=8, resolution=2.1).classification == "tie"
    assert compare_latency([([5], [10])]) is None


def test_pre_2_3_torch_without_unsigned_dtypes_and_boundary_errors(monkeypatch):
    torch = pytest.importorskip("torch")
    from compilerinfra_bench import SentinelGuard, evaluate_outputs

    for attr in ("uint16", "uint32", "uint64", "float8_e4m3fn"):
        if hasattr(torch, attr):
            monkeypatch.delattr(torch, attr)

    t16 = torch.tensor([1.0, -2.5], dtype=torch.float16)
    assert evaluate_outputs(t16, t16).passed
    u32 = np.array([0, 2**32 - 1], dtype=np.uint32)
    assert evaluate_outputs(u32, u32).passed
    u64 = np.array([0, 2**64 - 1], dtype=np.uint64)
    assert evaluate_outputs(u64, u64).passed

    guard = SentinelGuard()
    buf = guard.allocate_torch((4,), "f16", "cpu")
    buf.zero_()
    assert guard.verify() == (2, None)
    with pytest.raises(TypeError, match="not supported by torch"):
        guard.allocate_torch((4,), "u16", "cpu")
    with pytest.raises(TypeError, match="unsupported torch.Tensor dtype"):
        evaluate_outputs(torch.ones(2, dtype=torch.complex64), torch.ones(2, dtype=torch.complex64))


def test_oracle_capture_transfers_numerical_permissions(tmp_path):
    from types import SimpleNamespace
    from intent_bench.oracle import validate_captured

    subnormal = np.float32(1e-40)
    flushed = np.array([0.0, 0.0], dtype=np.float32)
    exact = np.array([subnormal, subnormal], dtype=np.float32)

    def prepare(case, args, env):
        return PreparedCall(
            lambda: None,
            lambda: flushed.copy(),
            permissions=lambda: {"denormal_mode": "preserve-sign", "allow_subnormal_ftz": True},
        )

    bench = Workload(
        "examples/custom.py:bench",
        [Case("ftz")],
        lambda c, s: (exact.copy(),),
        {"cand": Implementation("cand", prepare)},
        oracle=lambda c, a: exact.copy(),
    )
    oracle_dir = tmp_path / "oracle"
    row, = benchmark(bench, measurement=Measurement(enabled=False), oracle_output=oracle_dir)
    assert row.metadata["numerical_permissions"]["allow_subnormal_ftz"] is True

    monkeypatch_bench_load = lambda req_workload: bench
    import intent_bench.loading as loading_mod

    orig_load = loading_mod.load_workload
    loading_mod.load_workload = monkeypatch_bench_load
    try:
        req = SimpleNamespace(workload="subnormal_ftz", environment=Environment(name="cpu", device="cpu"))
        without_perms = validate_captured(
            req,
            tmp_path,
            [
                {
                    "case": row.case,
                    "implementation": row.implementation,
                    "capture": row.metadata["oracle_capture"],
                    "permissions": {},
                }
            ],
        )
        validated = validate_captured(
            req,
            tmp_path,
            [
                {
                    "case": row.case,
                    "implementation": row.implementation,
                    "capture": row.metadata["oracle_capture"],
                    "permissions": row.metadata.get("numerical_permissions", {}),
                }
            ],
        )
    finally:
        loading_mod.load_workload = orig_load

    assert without_perms[0]["numerical_verdict"]["next_action"].startswith("bug_candidate:")
    assert validated[0]["numerical_verdict"]["next_action"].startswith("numerical_permission:")
    assert validated[0]["numerical_verdict"]["permissions"]["allow_subnormal_ftz"] is True


def test_provenance_records_lightweight_versions():
    import hashlib
    from compilerinfra.measured import artifact_provenance

    payload = b'{"version":2}'
    header = {
        "compilation_id": "comp-1",
        "compiler_candidate": "cand-1",
        "artifact_sha256": hashlib.sha256(payload).hexdigest(),
        "decisions": [],
        "numerical_permissions": {"fastmath": "none"},
        "root_sha256": "0" * 64,
        "exit": "mock_exit",
        "configuration": {},
        "fingerprint": {".": {"revision": "111111111111", "changes": "aa" * 32}},
        "provenance": {
            "fingerprint": {".": {"revision": "111111111111", "changes": "aa" * 32}},
            "product": {"name": "mock_product", "version": "2.1.0"},
            "compilerinfra": {"version": "0.6.0"},
        },
    }
    header_bytes = json.dumps(header).encode("utf-8")
    cimeas_pkg = b"CIMEAS1\n" + str(len(header_bytes)).encode("ascii") + b"\n" + header_bytes + payload

    def make_prepare(prov_override=None):
        def prepare(case, args, env):
            base = artifact_provenance(cimeas_pkg)
            if prov_override:
                for k, v in prov_override.items():
                    base[k] = {**base.get(k, {}), **v} if isinstance(v, dict) else v
            return PreparedCall(
                lambda: None,
                lambda: args[0] + 1,
                scopes=("operator", "host_call"),
                provenance=lambda: base,
            )

        return prepare

    bench_ok = Workload(
        "prov_ok",
        [Case("one")],
        lambda c, s: (np.ones(4, dtype=np.float32),),
        {
            "base": callable_implementation("base", lambda x: x + 1),
            "cand": Implementation("cand", make_prepare({"downstream_toolchains": {"mock_cc": {"version": "1.2.3"}}})),
        },
        oracle=lambda c, a: a[0] + 1,
    )
    rows_ok = benchmark(bench_ok, baseline="base", measurement=Measurement(scope="host_call", samples=2, warmup=0))
    cand_ok = rows_ok[1]
    assert cand_ok.status == "passed" and cand_ok.speedup > 0
    prov = cand_ok.metadata["provenance"]
    assert prov["artifact"]["source"] == "CIMEAS1"
    assert prov["components"]["product"]["revision"] == "111111111111"
    assert prov["components"]["mock_cc"]["version"] == "1.2.3"

    def failing_prepare(case, args, env):
        err = RuntimeError("downstream dialect op mismatch")
        err.stage = "compile"
        err.provenance = {"downstream_toolchains": {"mock_launcher": {"version": "0.2.0"}}}
        raise err

    bench_fail = Workload(
        "prov_compile_fail",
        [Case("one")],
        lambda c, s: (np.ones(4, dtype=np.float32),),
        {"cand": Implementation("cand", failing_prepare)},
        oracle=lambda c, a: a[0] + 1,
    )
    row_fail, = benchmark(bench_fail, measurement=Measurement(enabled=False))
    assert row_fail.status == "compilation_failed"
    assert row_fail.metadata["provenance"]["components"]["mock_launcher"]["version"] == "0.2.0"

def test_contention_dispersion(tmp_path, monkeypatch):
    from compilerinfra_bench import evaluate_round_dispersion
    from intent_bench.results import table
    from intent_bench.service import RunOutcome

    def make_steady_prepare(samples):
        def prepare(case, args, env):
            out = args[0] + 1
            return PreparedCall(
                launch=lambda: None,
                result=lambda: out,
                native_measure=lambda settings: list(samples),
                timing="mock_native",
                device="cpu",
            )

        return prepare

    # 1. Gross within-run dispersion emits an advisory warning without invalidating the row.
    wl_disp = Workload(
        "contended_disp",
        [Case("one")],
        lambda c, s: (np.ones(4, dtype=np.float32),),
        {
            "base": Implementation("base", make_steady_prepare([8.00, 8.05, 8.02, 8.01, 8.03, 8.02])),
            "noisy": Implementation("noisy", make_steady_prepare([7.02, 7.10, 15.80, 15.90, 7.05, 15.84])),
        },
        oracle=lambda c, a: a[0] + 1,
    )
    rows = benchmark(wl_disp, baseline="base", measurement=Measurement(samples=6, warmup=0))
    base_row, noisy_row = rows
    assert base_row.status == "passed"
    assert noisy_row.correctness == "passed"
    assert noisy_row.status == "passed"
    assert noisy_row.speedup is not None
    assert noisy_row.metadata["contention"]["warn"] is True
    assert RunOutcome(rows, tmp_path).exit_code == 0
    cli_text = table(rows)
    assert "WARNING [contention]:" in cli_text
    assert "contention_warning:" in cli_text

    # 2. External CPU occupancy emits an advisory warning while keeping status passed.
    from compilerinfra_bench.devices import find_device_adapter

    cpu_adapter = find_device_adapter("cpu")
    monkeypatch.setattr(cpu_adapter, "begin_occupancy_probe", lambda dev: {"mock": True})
    monkeypatch.setattr(
        cpu_adapter,
        "end_occupancy_probe",
        lambda dev, snap: {
            "warn": True,
            "reason": "external processes on timed CPUs (0..7) consumed 12 ticks",
        },
    )
    wl_occ = Workload(
        "contended_occ",
        [Case("one")],
        lambda c, s: (np.ones(4, dtype=np.float32),),
        {"cand": Implementation("cand", make_steady_prepare([7.02, 7.03, 7.01, 7.02, 7.04, 7.02]))},
        oracle=lambda c, a: a[0] + 1,
    )
    occ_row, = benchmark(wl_occ, measurement=Measurement(samples=6, warmup=0))
    assert occ_row.status == "passed"
    assert occ_row.metadata["contention"]["warn"] is True
    assert "consumed 12 ticks" in occ_row.metadata["contention"]["summary"]

    # 3. Cross-round median drift reports an advisory warning.
    drift = evaluate_round_dispersion(
        [[7.01, 7.02, 7.03, 7.02], [15.80, 15.84, 15.88, 15.84], [7.09, 7.10, 7.11, 7.10]]
    )
    assert drift["warn"] is True
    assert drift["rel_drift"] > 1.0


def test_declarative_strongest_reference_selection():
    from compilerinfra_bench import CandidateMeasurement, select_strongest_reference
    from intent_bench.scoreboard import scoreboard_candidates_for

    # 1. All 64 scoreboard workloads declaratively expose compiled + eager/library candidates.
    cpu_rms = scoreboard_candidates_for("rms_norm_backward", device_kind="cpu")
    by_impl = {c["implementation"]: c["category"] for c in cpu_rms}
    assert by_impl["inductor"] == "compiled"
    assert by_impl["aten:cpu"] == "eager"
    assert by_impl["torch"] == "eager"

    # Fast same-device mature baselines participate openly on default tier; numerical verification decides eligibility.
    ret_cuda = {c["implementation"] for c in scoreboard_candidates_for("group7/retention_recurrence", device_kind="cuda")}
    assert {"torch", "aten:source", "inductor"}.issubset(ret_cuda)
    ln_cpu = {c["implementation"] for c in scoreboard_candidates_for("program/layer_norm", device_kind="cpu")}
    assert {"torch", "ggml", "aten:cpu", "mojo", "aten:source", "inductor"}.issubset(ln_cpu)
    ln_cuda = {c["implementation"] for c in scoreboard_candidates_for("program/layer_norm", device_kind="cuda")}
    assert {"torch", "triton", "aten:source", "inductor"}.issubset(ln_cuda)
    unscaled_cpu = {c["implementation"] for c in scoreboard_candidates_for("group7/attention_unscaled_max", device_kind="cpu")}
    assert {"inductor", "aten:cpu", "torch", "aten:source"}.issubset(unscaled_cpu)

    # 2. Primary baseline picks fastest across compiled/library/eager; eager stays auxiliary.
    v2_rounds = ([13000.0, 13050.0, 13100.0, 13050.0],) * 3
    sel = select_strongest_reference(
        v2_rounds,
        [
            CandidateMeasurement("aten:cpu", "eager", "passed", ([118000.0, 118100.0, 118200.0, 118050.0],) * 3),
            CandidateMeasurement("inductor", "compiled", "passed", ([8550.0, 8600.0, 8650.0, 8600.0],) * 3),
        ],
    )
    assert sel.reference == "inductor"
    assert sel.classification == "slower"
    assert sel.classification_zh == "慢"
    assert sel.eager_reference == "aten:cpu"
    assert sel.eager_us == 118075.0
    assert sel.compiled_status == "selected"

    # 3. Failed Inductor records explicit reason and falls back to next-strongest valid reference.
    sel_fb = select_strongest_reference(
        ([50.0, 51.0, 50.5, 50.2],) * 3,
        [
            CandidateMeasurement(
                "inductor",
                "compiled",
                "compilation_failed",
                (),
                error="BackendCompilerFailed: cnas cannot load .mlisa",
            ),
            CandidateMeasurement("cnnl", "library", "passed", ([65.0, 66.0, 65.5, 65.2],) * 3),
            CandidateMeasurement("aten:source", "eager", "passed", ([420.0, 422.0, 421.0, 420.5],) * 3),
        ],
    )
    assert sel_fb.reference == "cnnl"
    assert sel_fb.classification == "faster"
    assert sel_fb.eager_reference == "aten:source"
    assert sel_fb.compiled_status == "failed"
    assert "cnas cannot load .mlisa" in sel_fb.compiled_note


def test_scoreboard_uses_recorded_timer_floor():
    from compilerinfra_bench import CandidateMeasurement
    from intent_bench.scoreboard import evaluate_scoreboard_row

    def measurement(name, us, floor):
        return CandidateMeasurement.from_results([{
            "implementation": name, "status": "passed", "samples_ms": [us / 1000] * 5,
            "metadata": {"timer_floor_us": floor},
        }])

    for label in ("5090d", "other"):
        for floor, expected in ((0.5, "faster"), (1.5, "tie")):
            selection, _ = evaluate_scoreboard_row(
                measurement("v2", 6, 0.5), [measurement("reference", 7, floor)],
                device=label, exit_name="triton", workload="softmax", case="short",
            )
            assert selection.classification == expected


def test_mlu_softmax_approximate_div_tier_and_readme_sync(tmp_path):
    import csv
    from intent_bench.implementations.v2_program import resolve_variant_symbol
    from intent_bench.model import Environment
    from intent_bench.scoreboard import (
        SCOREBOARD_FIELDS,
        SCOREBOARD_README_END,
        SCOREBOARD_README_START,
        infer_semantic_tier,
        scoreboard_candidates_for,
        sync_readme_scoreboard_blocks,
    )

    # 1. MLU default tier openly exposes CNNL, torch, and aten:source; numerical check decides eligibility.
    mlu_def_row = {c["implementation"] for c in scoreboard_candidates_for("softmax", device_kind="mlu", tier="default")}
    assert {"aten:source", "cnnl"}.issubset(mlu_def_row)
    mlu_def_prog = {c["implementation"] for c in scoreboard_candidates_for("program/softmax", device_kind="mlu", tier="default")}
    assert {"aten:source", "cnnl", "torch"}.issubset(mlu_def_prog)
    env_def = Environment(device="mlu:0")
    assert resolve_variant_symbol("softmax", "softmax", env=env_def, device="mlu:0") == "softmax"

    # 2. MLU approximate_div tier pairs CNNL with softmax_approximate_div.
    mode_str = "归一化商 fastmath<arcp,afn>；u10 exp，IEEE 次正规数"
    assert infer_semantic_tier(mode_str, "64x1024-float16") == "approximate_div"
    mlu_app_row = {c["implementation"] for c in scoreboard_candidates_for("softmax", device_kind="mlu", tier="approximate_div")}
    assert "cnnl" in mlu_app_row
    env_app = Environment(device="mlu:0", options={"compilerinfra": {"semantic_tier": "approximate_div"}})
    assert resolve_variant_symbol("softmax", "softmax", env=env_app, device="mlu:0") == "softmax_approximate_div"
    assert resolve_variant_symbol("program/softmax", "softmax", env=env_app, device="mlu:0") == "softmax_approximate_div"

    # CPU and CUDA candidates remain unchanged.
    cuda_row = {c["implementation"] for c in scoreboard_candidates_for("softmax", device_kind="cuda", tier="default")}
    assert {"inductor", "triton", "cutile", "torch", "aten:source"}.issubset(cuda_row)

    # 3. Marked README blocks refresh automatically from scoreboard CSV.
    csv_file = tmp_path / "sb.csv"
    with csv_file.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(SCOREBOARD_FIELDS))
        writer.writeheader()
        for ex, dev, cls in [("triton", "5090d", "快"), ("bangc", "mlu370", "无有效对照")]:
            row = {k: "" for k in SCOREBOARD_FIELDS}
            row.update(device=dev, exit=ex, workload="softmax", case="author", classification=cls)
            writer.writerow(row)
    en_md = tmp_path / "README.md"
    zh_md = tmp_path / "README.zh-CN.md"
    en_md.write_text(f"# Title\n{SCOREBOARD_README_START}\nold\n{SCOREBOARD_README_END}\nFooter\n", encoding="utf-8")
    zh_md.write_text(f"# 标题\n### 当前五出口同语义计分板\n{SCOREBOARD_README_START}\n旧\n{SCOREBOARD_README_END}\n尾\n", encoding="utf-8")
    res = sync_readme_scoreboard_blocks(csv_file, [en_md, zh_md])
    assert len(res["updated"]) == 2
    assert "**2 complete calls**" in en_md.read_text(encoding="utf-8")
    assert "Footer" in en_md.read_text(encoding="utf-8")
    assert "**2 项完整调用**" in zh_md.read_text(encoding="utf-8")
    assert "尾" in zh_md.read_text(encoding="utf-8")


def test_xdg_default_output_root_and_runs_latest_symlink(tmp_path, monkeypatch):
    import os
    from intent_bench.output import output_root
    from intent_bench.request import RunRequest
    from intent_bench.service import execute_local

    xdg_state = tmp_path / "xdg-state"
    xdg_cfg = tmp_path / "xdg-cfg"
    monkeypatch.delenv("INTENT_BENCH_OUTPUT_ROOT", raising=False)
    monkeypatch.setenv("XDG_STATE_HOME", str(xdg_state))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(xdg_cfg))

    root = output_root()
    assert root == (xdg_state / "intent-bench").absolute()

    req = RunRequest(
        "examples/custom.py:bench",
        ("mutable",),
        Environment(name="local", device="cpu"),
        Measurement(enabled=False),
    )
    out1 = execute_local(req)
    out2 = execute_local(req)

    assert out1.directory != out2.directory
    assert out1.directory.parent == root / "runs"
    assert out2.directory.parent == root / "runs"
    assert (out1.directory / "results.json").is_file()
    assert (out2.directory / "results.json").is_file()
    latest = root / "latest"
    assert latest.is_symlink()
    assert os.readlink(latest) == f"runs/{out2.directory.name}"
    assert len(read(latest)) == 1


def test_engine_never_overwrites_oracle_expected_with_baseline_output():
    w = Workload(
        "no_error_compounding",
        [Case("scalar", {})],
        lambda case, seed: (np.array([1.0], dtype=np.float32),),
        {
            "lib_base": Implementation(
                "lib_base",
                lambda case, inputs, env: PreparedCall(
                    lambda: None,
                    lambda: np.array([1.0 + 8.0e-4], dtype=np.float32),
                ),
            ),
            "candidate": Implementation(
                "candidate",
                lambda case, inputs, env: PreparedCall(
                    lambda: None,
                    lambda: np.array([1.0 + 5.0e-3], dtype=np.float32),
                ),
            ),
        },
        oracle=lambda case, inputs: (
            np.array([1.0], dtype=np.float64)
            if inputs[0].dtype == np.float64
            else np.array([1.0 + 1.0e-4], dtype=np.float32)
        ),
    )
    results = {
        r.implementation: r
        for r in benchmark(
            w,
            implementations=["lib_base", "candidate"],
            baseline="lib_base",
            environment=Environment(device="cpu"),
            measurement=Measurement(enabled=False),
        )
    }
    assert results["lib_base"].status == "passed"
    assert results["lib_base"].metadata["numerical_verdict"]["reference_source"] == "oracle"
    assert results["candidate"].status == "numerical_failed"
    assert results["candidate"].metadata["numerical_verdict"]["reference_source"] == "oracle"


def test_no_provider_uses_non_primary_baseline_suppression():
    from intent_bench.providers import providers

    reg = providers()
    for prov in reg.providers:
        for claim in prov.claims:
            for st in claim.semantic_tiers:
                assert st.scoreboard_primary, f"{prov.name}:{claim.tag}:{claim.implementation}:{st.tier}"


