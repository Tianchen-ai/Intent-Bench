from types import SimpleNamespace
import pytest

from compilerinfra_bench import cuda_event_batch, measure_call as measure
from compilerinfra_bench.timing import _measure_python
from intent_bench import Measurement, PreparedCall
from intent_bench.results import compare, table


def test_retention_call_reads_gamma_at_launch():
    torch = pytest.importorskip("torch")
    from intent_bench import Environment
    from intent_bench.workloads.attention import build

    x = torch.ones((1, 3, 1, 1), dtype=torch.bfloat16)
    gamma = torch.tensor([0.5])
    call = build("retention_recurrence").implementations["aten:cpu"].prepare(
        None, (x, x, x, gamma, 1.0), Environment(device="cpu")
    )
    for decay, expected in ((0.5, 1.75), (0.25, 1.3125)):
        gamma.fill_(decay)
        call.launch()
        sequence, final_state = call.result()
        assert sequence[0, -1, 0, 0].item() == expected
        assert final_state.item() == expected


def test_cuda_reset_and_flush_are_outside_each_event_interval():
    log = []
    class Event:
        def __init__(self, **kwargs):
            pass
        def record(self):
            log.append("event")
        def elapsed_time(self, end):
            return 0.25
    torch = SimpleNamespace(cuda=SimpleNamespace(Event=Event))
    call = PreparedCall(lambda: log.append("run"), lambda: None,
                        reset=lambda: log.append("reset"), synchronize=lambda: log.append("sync"))
    samples = _measure_python(
        call,
        Measurement("cuda_event", 2, 1),
        lambda: log.append("flush"),
        batch_override=lambda count, before: cuda_event_batch(call, count, before, torch),
    )
    assert samples == [0.25, 0.25]
    assert log == ["reset", "flush", "run", "sync",
                   "reset", "flush", "event", "run", "event",
                   "reset", "flush", "event", "run", "event", "sync"]


def test_cuda_and_mlu_l2_flush_sizing_and_outside_notifier_order(monkeypatch):
    import ctypes as C
    from contextlib import contextmanager
    from compilerinfra_bench.devices import cuda as cuda_dev, mlu as mlu_dev

    events = []

    class FakeBuf:
        def __init__(self, words):
            self.words = words
        def numel(self):
            return self.words
        def zero_(self):
            events.append(("zero", self.words * 4))

    @contextmanager
    def fake_stream_ctx(s):
        events.append(("stream_enter", s))
        yield
        events.append(("stream_exit", s))

    monkeypatch.setattr(cuda_dev, "_CUDA_FLUSH_BUFFERS", {})
    monkeypatch.setattr(mlu_dev, "_MLU_FLUSH_BUFFERS", {})

    # 96 MiB L2 (like RTX 5090 D) -> max(256 MiB, 192 MiB) = 256 MiB; 192 MiB L2 -> 384 MiB.
    for l2_mib, expected_mib in ((96, 256), (192, 384)):
        fake_torch = SimpleNamespace(
            int32="int32",
            device=lambda d, idx=None: ("cuda", idx if idx is not None else 0),
            empty=lambda words, dtype, device: FakeBuf(words),
            cuda=SimpleNamespace(
                current_device=lambda: 0,
                get_device_properties=lambda dev: SimpleNamespace(L2_cache_size=l2_mib << 20),
            ),
        )
        call = PreparedCall(lambda: None, lambda: None, device="cuda:0")
        fn = cuda_dev._cuda_flush(fake_torch, call, Measurement(cache="flush"))
        assert call.metadata["cache_policy"] == "flush_l2"
        assert call.metadata["cache_bytes"] == expected_mib << 20
        assert call.metadata["l2_cache_bytes"] == l2_mib << 20
        fn()
        assert events[-1] == ("zero", expected_mib << 20)

    # MLU cnrt_timer: flush must execute after reset and strictly before cnrtPlaceNotifier(marks[0]).
    events.clear()
    fake_mlu_torch = SimpleNamespace(
        int32="int32",
        device=lambda d, idx=None: ("mlu", 0),
        empty=lambda words, dtype, device: FakeBuf(words),
        mlu=SimpleNamespace(
            current_device=lambda: 0,
            get_device_properties=lambda dev: SimpleNamespace(L2_cache_size=48 << 20),
            stream=fake_stream_ctx,
        ),
    )

    class FakeCnrt:
        def cnrtNotifierCreate(self, ptr):
            return 0
        def cnrtPlaceNotifier(self, mark, s):
            events.append("notifier")
            return 0
        def cnrtNotifierDuration(self, m0, m1, out_us):
            C.cast(out_us, C.POINTER(C.c_float))[0] = 42.0
            return 0
        def cnrtNotifierDestroy(self, mark):
            return 0

    monkeypatch.setattr(mlu_dev, "_load_cnrt", lambda: FakeCnrt())
    mcall = PreparedCall(lambda: events.append("launch"), lambda: None, device="mlu:0")
    stream = SimpleNamespace(handle=1234, synchronize=lambda: events.append("sync"))
    flush_fn = mlu_dev._mlu_flush(fake_mlu_torch, mcall, stream, Measurement(cache="flush"))
    assert mcall.metadata["cache_policy"] == "flush_l2"
    assert mcall.metadata["cache_bytes"] == 256 << 20
    out_ms = mlu_dev.cnrt_timer(
        mcall.launch,
        stream,
        SimpleNamespace(warmup=1, samples=2),
        reset=lambda: events.append("reset"),
        flush=flush_fn,
    )
    assert len(out_ms) == 2 and all(abs(x - 0.042) < 1e-6 for x in out_ms)
    assert events == [
        "reset", "launch", "sync",
        "reset", ("stream_enter", stream), ("zero", 256 << 20), ("stream_exit", stream),
        "notifier", "launch", "notifier", "sync",
        "reset", ("stream_enter", stream), ("zero", 256 << 20), ("stream_exit", stream),
        "notifier", "launch", "notifier", "sync",
    ]


def test_native_calibration_stays_in_native_worker():
    counts = []
    def native(settings):
        counts.append((settings.warmup, settings.samples))
        return [2.0] * settings.samples
    def forbidden():
        raise AssertionError("do not time transport by calling run")
    call = PreparedCall(forbidden, lambda: None, native_measure=native, timing="cnrt_notifier")
    samples, method = measure(call, Measurement(warmup_ms=4, rep_ms=10))
    assert counts == [(0, 1), (1, 5), (2, 5)] and len(samples) == 5 and method == "cnrt_notifier"


def test_native_sample_budget_includes_eviction_without_reporting_it(monkeypatch):
    ticks = iter((0, 50_000_000))
    monkeypatch.setattr("compilerinfra_bench.timing.time.perf_counter_ns", lambda: next(ticks))
    counts = []
    def native(settings):
        counts.append((settings.warmup, settings.samples))
        return [0.001] * settings.samples
    call = PreparedCall(lambda: None, lambda: None, native_measure=native)
    samples, _ = measure(call, Measurement(warmup_ms=25, rep_ms=100))
    assert counts == [(0, 1), (1, 5), (3, 10)]
    assert samples == [0.001] * 10
    assert call.metadata['sampling_cycle_ms'] == 10


def test_explicit_native_counts_remain_exact():
    counts = []
    def native(settings):
        counts.append((settings.warmup, settings.samples))
        return [0.001] * settings.samples
    samples, _ = measure(PreparedCall(lambda: None, lambda: None, native_measure=native),
                         Measurement(samples=11, warmup=2))
    assert counts == [(2, 11)] and samples == [0.001] * 11


def test_slow_native_kernel_uses_requested_budget_after_pilot():
    counts = []
    def native(settings):
        counts.append((settings.warmup, settings.samples))
        return [23000.0] * settings.samples
    samples, _ = measure(PreparedCall(lambda: None, lambda: None, native_measure=native),
                         Measurement(samples=3))
    assert counts == [(0, 1), (1, 3)]
    assert samples == [23000.0] * 3


def test_operator_does_not_fall_back_to_python_cpu_timing():
    def forbidden():
        raise AssertionError("unsupported timing must fail before calling Python")
    call = PreparedCall(forbidden, lambda: None)
    with pytest.raises(NotImplementedError, match="native timer"):
        measure(call, Measurement())
    with pytest.raises(ValueError, match="host_call"):
        measure(call, Measurement(method="host"))


def test_default_output_is_latency_and_optional_single_throughput():
    row = dict(workload="add", case="large", implementation="mine", status="passed", correctness="passed",
               device="cuda:0", method="cuda_event", scope="prepared_call", median_ms=0.25, parameters={},
               metrics={}, metadata={"cache_policy": "flush_l2"})
    output = table([row])
    assert "latency ms" in output and "speedup" not in output and "throughput" not in output
    row["metrics"] = {"gbps": 128}
    assert "128 GB/s" in table([row])
    warm = {**row, "metadata": {"cache_policy": "warm"}}
    assert {r["change"] for r in compare([row], [warm])} == {"added", "removed"}


def test_cpu_worker_sets_threads_and_affinity_before_runtime_imports(tmp_path):
    import json
    import os
    import subprocess
    import sys

    allowed = sorted(os.sched_getaffinity(0))
    chosen = allowed[: min(2, len(allowed))]
    req_path = tmp_path / "request.json"
    req_path.write_text(
        json.dumps(
            {
                "environment": {"device": "cpu", "threads": len(chosen), "cpus": chosen},
            }
        )
    )
    probe = (
        "import json, os, sys\n"
        "from pathlib import Path\n"
        "from intent_bench.worker import bootstrap_worker_process\n"
        "raw = json.loads(Path(sys.argv[1]).read_text())\n"
        "bootstrap_worker_process(raw)\n"
        "assert 'torch' not in sys.modules and 'numpy' not in sys.modules\n"
        "print(json.dumps({'omp': os.environ.get('OMP_NUM_THREADS'), "
        "'mkl': os.environ.get('MKL_NUM_THREADS'), "
        "'openblas': os.environ.get('OPENBLAS_NUM_THREADS'), "
        "'affinity': sorted(os.sched_getaffinity(0))}))\n"
    )
    out = subprocess.check_output([sys.executable, "-c", probe, str(req_path)], text=True)
    parsed = json.loads(out.strip())
    assert parsed["omp"] == str(len(chosen))
    assert parsed["mkl"] == str(len(chosen))
    assert parsed["openblas"] == str(len(chosen))
    assert parsed["affinity"] == chosen


def test_sample_timer_calibrates_sub_tick_repeat():
    from compilerinfra_bench import sample_native_call, sample_timer

    calls = []

    class RepeatTimer:
        supports_repeat = True

        def run(self, repeat=1):
            calls.append(repeat)
            return 0.0 if repeat < 4 else 0.02

    settings = SimpleNamespace(warmup=1, samples=3, cache="warm")
    metadata = {}
    samples = sample_timer(RepeatTimer(), settings, None, metadata=metadata)
    assert calls == [1, 1, 2, 4, 4, 4]
    assert samples == [0.02, 0.02, 0.02]
    assert metadata["timer_repeat"] == 4

    non_idempotent_calls = []
    restores = []

    class MutatingTimer:
        supports_repeat = True

        def run(self, repeat=1):
            non_idempotent_calls.append(repeat)
            return 0.01

    samples = sample_timer(MutatingTimer(), settings, lambda: restores.append(1))
    assert non_idempotent_calls == [1, 1, 1, 1]
    assert len(restores) == 4
    assert samples == [0.01, 0.01, 0.01]

    native_meta = {}
    native_samples = sample_native_call(lambda: 0.25, settings, lambda: None, metadata=native_meta)
    assert native_samples == [0.25, 0.25, 0.25]
    assert native_meta == {"cache_policy": "warm"}


def test_torch_free_domain_inputs_and_rvv_weft_registration(monkeypatch):
    import numpy as np
    import sys
    from intent_bench.exits import override_product_exits
    from intent_bench.workloads import indexing, rvv
    from intent_bench.workloads._domain_common import transfer_tensors

    with override_product_exits(
        {
            "weft": {"device_kind": "cpu"},
            "triton": {"device_kind": "cuda"},
        }
    ):
        for rvv_name in rvv.NAMES:
            workload = rvv.build(rvv_name)
            assert "intent-v2:weft" in workload.implementations

    monkeypatch.setitem(sys.modules, "torch", None)
    w = indexing.build("topk_rows")
    case = indexing.Case("small", dict(rows=4, cols=16, k=8))
    data = w.inputs(case, 7)
    assert isinstance(data[0], np.ndarray)
    transferred = transfer_tensors(data, "cpu")
    assert isinstance(transferred[0], np.ndarray) and transferred[0].flags.c_contiguous

