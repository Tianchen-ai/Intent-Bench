"""In-process ctypes bindings for CNNL and GGML native shared libraries."""
from __future__ import annotations

from contextlib import contextmanager
import ctypes as C
import fcntl
import hashlib
import os
from pathlib import Path
import platform
import shlex
import subprocess
import time
from typing import Any

import numpy as np

from ..model import EnvironmentUnavailable, PreparedCall


_LOADED_LIBS: dict[Path, C.CDLL] = {}


def _native_cache_dir() -> Path:
    xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
    base = Path(xdg).expanduser() if xdg else (Path.home() / ".cache")
    target = base / "intent-bench" / "native"
    target.mkdir(parents=True, exist_ok=True)
    return target


def _to_numpy(value: Any) -> np.ndarray:
    if isinstance(value, np.ndarray):
        return value
    if hasattr(value, "detach") and hasattr(value, "cpu"):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _compile_shared_library(source_path: Path, compiler_cmd: list[str], stem: str) -> tuple[C.CDLL, float]:
    digest_input = hashlib.sha256()
    digest_input.update(source_path.read_bytes())
    digest_input.update("\0".join(compiler_cmd).encode("utf-8"))
    key = f"{stem}-{digest_input.hexdigest()[:16]}"
    cache_dir = _native_cache_dir()
    so_path = cache_dir / f"{key}.so"
    lock_path = cache_dir / f"{key}.lock"
    compile_seconds = 0.0
    if not so_path.is_file():
        with lock_path.open("a+") as lock_fd:
            fcntl.flock(lock_fd, fcntl.LOCK_EX)
            if not so_path.is_file():
                tmp_so = cache_dir / f".{key}.{os.getpid()}.so"
                start = time.perf_counter()
                proc = subprocess.run(
                    [*compiler_cmd, "-o", str(tmp_so)],
                    text=True,
                    capture_output=True,
                )
                if proc.returncode:
                    tmp_so.unlink(missing_ok=True)
                    raise RuntimeError(proc.stdout + proc.stderr)
                os.replace(tmp_so, so_path)
                compile_seconds = time.perf_counter() - start
    lib = _LOADED_LIBS.get(so_path)
    if lib is None:
        lib = C.CDLL(str(so_path))
        _LOADED_LIBS[so_path] = lib
    return lib, compile_seconds


def _host_env_metadata(compile_seconds: float) -> dict[str, Any]:
    return {
        "machine": platform.node(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "transport": "local",
        "native_compile_seconds": compile_seconds,
    }


class _CnnlOperator:
    def __init__(self, operation: str, inputs: Any, device_index: int, neuware: Path) -> None:
        cnrt_so = neuware / "lib64" / "libcnrt.so"
        cnnl_hdr = neuware / "include" / "cnnl.h"
        if not cnrt_so.is_file() or not cnnl_hdr.is_file():
            raise EnvironmentUnavailable(f"NeuWare CNNL/CNRT SDK not found under {neuware}")
        src = Path(__file__).parents[1] / "native" / "cnnl_ops.cpp"
        cxx = shlex.split(os.environ.get("CXX", "c++"))
        cmd = [
            *cxx,
            "-std=c++17",
            "-O3",
            "-shared",
            "-fPIC",
            str(src),
            f"-I{neuware / 'include'}",
            f"-L{neuware / 'lib64'}",
            f"-Wl,-rpath,{neuware / 'lib64'}",
            "-lcnnl",
            "-lcnrt",
        ]
        self.device_index = device_index
        self.buffers: list[C.c_void_p] = []
        self.notifiers: list[C.c_void_p] = []
        self.context = C.c_void_p()
        self.queue = C.c_void_p()
        self._closed = False

        self.runtime = _LOADED_LIBS.get(cnrt_so)
        if self.runtime is None:
            self.runtime = C.CDLL(str(cnrt_so))
            _LOADED_LIBS[cnrt_so] = self.runtime
        signatures = {
            "cnrtGetDevice": [C.POINTER(C.c_int)],
            "cnrtSetDevice": [C.c_int],
            "cnrtMalloc": [C.POINTER(C.c_void_p), C.c_size_t],
            "cnrtMemcpy": [C.c_void_p, C.c_void_p, C.c_size_t, C.c_int],
            "cnrtFree": [C.c_void_p],
            "cnrtQueueCreate": [C.POINTER(C.c_void_p)],
            "cnrtQueueSync": [C.c_void_p],
            "cnrtQueueDestroy": [C.c_void_p],
            "cnrtNotifierCreate": [C.POINTER(C.c_void_p)],
            "cnrtNotifierDestroy": [C.c_void_p],
            "cnrtPlaceNotifier": [C.c_void_p, C.c_void_p],
            "cnrtNotifierDuration": [C.c_void_p, C.c_void_p, C.POINTER(C.c_float)],
        }
        for fn_name, sig in signatures.items():
            fn = getattr(self.runtime, fn_name)
            fn.argtypes = sig
            fn.restype = C.c_int

        self.lib, self.compile_seconds = _compile_shared_library(src, cmd, "cnnl_ops")
        self.lib.source_create.argtypes = [C.POINTER(C.c_void_p), C.c_void_p, C.c_int, C.c_int, C.c_int, C.c_int]
        self.lib.source_create.restype = C.c_int
        self.lib.source_run.argtypes = [C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p]
        self.lib.source_run.restype = C.c_int
        self.lib.source_destroy.argtypes = [C.c_void_p]
        self.lib.source_destroy.restype = None
        self.lib.cnnlGetErrorString.argtypes = [C.c_int]
        self.lib.cnnlGetErrorString.restype = C.c_char_p

        try:
            with self._device_guard():
                self._cnrt("cnrtQueueCreate", C.byref(self.queue))
                self.inputs = [np.ascontiguousarray(_to_numpy(v)) for v in inputs]
                rows, columns = self.inputs[0].shape
                depth = 0
                if operation == "matmul":
                    depth = columns
                    columns = self.inputs[1].shape[1]
                self.output = np.empty((rows, columns), dtype=np.float16)
                for arr in [*self.inputs, self.output]:
                    ptr = C.c_void_p()
                    self._cnrt("cnrtMalloc", C.byref(ptr), arr.nbytes)
                    self.buffers.append(ptr)
                    if arr is not self.output:
                        self._cnrt("cnrtMemcpy", ptr, arr.ctypes.data, arr.nbytes, 0)
                op_code = {"relu": 0, "softmax": 1, "matmul": 2, "layer_norm": 3, "gelu": 4}[operation]
                self._cnnl(
                    self.lib.source_create(C.byref(self.context), self.queue, op_code, rows, columns, depth)
                )
                for _ in range(2):
                    ev = C.c_void_p()
                    self._cnrt("cnrtNotifierCreate", C.byref(ev))
                    self.notifiers.append(ev)
        except BaseException:
            self.close()
            raise

    @contextmanager
    def _device_guard(self):
        prev = C.c_int(-1)
        has_prev = self.runtime.cnrtGetDevice(C.byref(prev)) == 0 and prev.value >= 0
        if not has_prev or prev.value != self.device_index:
            self._cnrt("cnrtSetDevice", self.device_index)
        try:
            yield
        finally:
            if has_prev and prev.value != self.device_index:
                self.runtime.cnrtSetDevice(prev.value)

    def _cnrt(self, name: str, *args: Any) -> None:
        code = getattr(self.runtime, name)(*args)
        if code:
            raise RuntimeError(f"{name}: CNRT error {code}")

    def _cnnl(self, code: int) -> None:
        if code:
            raise RuntimeError(self.lib.cnnlGetErrorString(code).decode())

    def _enqueue(self) -> None:
        rhs = self.buffers[1] if len(self.inputs) == 2 else None
        self._cnnl(self.lib.source_run(self.context, self.buffers[0], rhs, self.buffers[-1]))

    def run(self) -> None:
        with self._device_guard():
            self._enqueue()
            self._cnrt("cnrtQueueSync", self.queue)

    def result(self) -> np.ndarray:
        with self._device_guard():
            self._cnrt("cnrtMemcpy", self.output.ctypes.data, self.buffers[-1], self.output.nbytes, 2)
        return self.output.copy()

    def measure(self, samples: int, warmup: int) -> list[float]:
        with self._device_guard():
            for _ in range(warmup):
                self._enqueue()
                self._cnrt("cnrtQueueSync", self.queue)
            times: list[float] = []
            for _ in range(samples):
                self._cnrt("cnrtPlaceNotifier", self.notifiers[0], self.queue)
                self._enqueue()
                self._cnrt("cnrtPlaceNotifier", self.notifiers[1], self.queue)
                self._cnrt("cnrtQueueSync", self.queue)
                microseconds = C.c_float()
                self._cnrt("cnrtNotifierDuration", *self.notifiers, C.byref(microseconds))
                times.append(microseconds.value * 1e-3)
            return times

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        with self._device_guard():
            if self.queue.value:
                self.runtime.cnrtQueueSync(self.queue)
            if self.context.value:
                self.lib.source_destroy(self.context)
                self.context = C.c_void_p()
            for ev in self.notifiers:
                if ev.value:
                    self.runtime.cnrtNotifierDestroy(ev)
            self.notifiers.clear()
            for ptr in self.buffers:
                if ptr.value:
                    self.runtime.cnrtFree(ptr)
            self.buffers.clear()
            if self.queue.value:
                self.runtime.cnrtQueueDestroy(self.queue)
                self.queue = C.c_void_p()


class _GgmlOperator:
    def __init__(
        self,
        operation: str,
        inputs: Any,
        *,
        source: Path,
        libraries: Path,
        threads: int,
        cxx: str = "c++",
        epsilon: float = 0.0,
        reference: bool = False,
    ) -> None:
        if not (source / "ggml" / "include" / "ggml.h").is_file() or not libraries.is_dir():
            raise EnvironmentUnavailable(f"GGML headers/libraries not found at {source} / {libraries}")
        src = Path(__file__).parents[1] / "native" / "ggml_ops.cpp"
        cmd = [
            *shlex.split(cxx),
            "-O3",
            "-std=c++17",
            "-shared",
            "-fPIC",
            str(src),
            f"-I{source / 'ggml' / 'include'}",
            f"-L{libraries}",
            f"-Wl,-rpath,{libraries}",
            "-lggml",
            "-lggml-cpu",
            "-lggml-base",
        ]
        self.lib, self.compile_seconds = _compile_shared_library(src, cmd, "ggml_ops")
        self.lib.bench_create.argtypes = [C.c_int, C.c_void_p, C.c_void_p, C.c_int, C.c_int, C.c_int, C.c_int]
        self.lib.bench_create.restype = C.c_void_p
        self.lib.bench_row_create.argtypes = [
            C.c_int,
            C.c_bool,
            C.c_void_p,
            C.c_void_p,
            C.c_void_p,
            C.c_int,
            C.c_int,
            C.c_float,
            C.c_int,
        ]
        self.lib.bench_row_create.restype = C.c_void_p
        self.lib.bench_gated_delta_create.argtypes = [C.POINTER(C.c_void_p)] + [C.c_int] * 6
        self.lib.bench_gated_delta_create.restype = C.c_void_p
        self.lib.bench_run.argtypes = [C.c_void_p]
        self.lib.bench_run.restype = C.c_int
        self.lib.bench_output.argtypes = [C.c_void_p, C.c_void_p, C.c_int]
        self.lib.bench_output.restype = None
        self.lib.bench_state_output.argtypes = [C.c_void_p, C.c_void_p]
        self.lib.bench_state_output.restype = None
        self.lib.bench_measure.argtypes = [C.c_void_p, C.c_int]
        self.lib.bench_measure.restype = C.c_double
        self.lib.bench_destroy.argtypes = [C.c_void_p]
        self.lib.bench_destroy.restype = None
        self.lib.bench_error.argtypes = []
        self.lib.bench_error.restype = C.c_char_p
        self.lib.bench_packed_weight.argtypes = [C.c_void_p, C.c_void_p]
        self.lib.bench_packed_weight.restype = None
        self.lib.bench_packed_activation.argtypes = [C.c_void_p, C.c_void_p]
        self.lib.bench_packed_activation.restype = None

        self.context: int | None = None
        self._closed = False
        self.reference = reference
        self._keepalive: Any = None
        self._repeat: int | None = None

        if operation in ("softmax", "weighted_rms_norm", "relu", "transpose", "layer_norm"):
            x = np.ascontiguousarray(_to_numpy(inputs[0]))
            if x.dtype not in (np.float32, np.float16) or x.ndim != 2:
                raise ValueError("expected FP16 or FP32 row input")
            affine = operation == "layer_norm"
            weighted = operation == "weighted_rms_norm" or affine
            w = np.ascontiguousarray(_to_numpy(inputs[1])) if weighted else None
            bias = np.ascontiguousarray(_to_numpy(inputs[2])) if affine else None
            if weighted and (x.dtype != np.float32 or w.dtype != x.dtype or w.shape != (x.shape[1],)):
                raise ValueError("gain signature mismatch")
            if affine and (bias.shape != w.shape or bias.dtype != w.dtype):
                raise ValueError("bias signature mismatch")
            op_idx = ("softmax", "weighted_rms_norm", "relu", "transpose", "layer_norm").index(operation)
            self._keepalive = (x, w, bias)
            self.context = self.lib.bench_row_create(
                op_idx,
                x.dtype == np.float16,
                x.ctypes.data,
                w.ctypes.data if weighted else None,
                bias.ctypes.data if affine else None,
                x.shape[0],
                x.shape[1],
                epsilon,
                threads,
            )
            if not self.context:
                raise RuntimeError(self.lib.bench_error().decode())
            self.kind = 9 if weighted else 8
            self.output = np.empty(x.T.shape if operation == "transpose" else x.shape, dtype=x.dtype)
            self.reference = False
            return

        if operation == "gated_delta":
            self.kind = 6
            if reference:
                raise ValueError("GGML gated delta is a library baseline, not a numerical oracle")
            arrs = [_to_numpy(v) for v in inputs[:5]]
            q, k, v, gate, beta = arrs
            if any(val.dtype != np.uint16 or not val.flags.c_contiguous for val in arrs):
                raise ValueError("GGML gated delta binding requires contiguous BF16 storage bits")
            if q.ndim != 4 or k.shape != q.shape or v.ndim != 4:
                raise ValueError("GGML gated delta requires Q/K/V in [B,T,H,D] order")
            batch, tokens, k_heads, dimension = q.shape
            value_heads = v.shape[2]
            if (
                v.shape != (batch, tokens, value_heads, dimension)
                or value_heads % k_heads
                or gate.shape != (batch, tokens, value_heads)
                or beta.shape != gate.shape
            ):
                raise ValueError("GGML gated delta requires equal key/value dimensions and grouped heads")
            pointers = (C.c_void_p * 5)(*(val.ctypes.data for val in arrs))
            self._keepalive = (arrs, pointers)
            self.context = self.lib.bench_gated_delta_create(
                pointers, batch, tokens, k_heads, value_heads, dimension, threads
            )
            if not self.context:
                raise RuntimeError(self.lib.bench_error().decode())
            self.output = np.empty(v.shape, dtype=np.uint16)
            self.state = np.empty((batch, value_heads, dimension, dimension), dtype=np.float32)
            return

        a = _to_numpy(inputs[0])
        b = _to_numpy(inputs[1])
        self.kind = {
            "gemm": 0,
            "q4_projection": 1,
            "rms_norm": 2,
            "q4_dot": 3,
            "q8_quantize": 4,
            "q4_projection_packed": 5,
            "q4_dot_packed": 7,
            "q6_projection_packed": 8,
        }[operation]
        if self.kind in (5, 7, 8):
            expected_bytes = 210 if self.kind == 8 else 144
            if a.dtype != np.uint8 or a.ndim != 3 or a.shape[-1] != expected_bytes or not a.flags.c_contiguous:
                raise ValueError(f"packed K-quant weights require contiguous [N,G,{expected_bytes}] bytes")
            n, groups, _ = a.shape
            k = groups * 256
            if not b.flags.c_contiguous:
                raise ValueError("the GGML activation must be contiguous")
            if self.kind == 7:
                if b.dtype != np.uint8 or b.shape != (groups, 292):
                    raise ValueError("packed Q8_K dot input must be [G,292] bytes")
                m = 1
            else:
                if b.dtype != np.float32 or b.ndim != 2 or not (b.shape == (groups, 256) or b.shape[1] == k):
                    raise ValueError("FP32 activation must match the packed Q4_K reduction extent")
                b = b.reshape(-1, k)
                m = b.shape[0]
        else:
            a = np.ascontiguousarray(a)
            b = np.ascontiguousarray(b)
            m, k = b.shape
            n = a.shape[0]
        self.a = a
        self.b = b
        self._keepalive = (a, b)
        self.context = self.lib.bench_create(self.kind, a.ctypes.data, b.ctypes.data, m, n, k, threads)
        if not self.context:
            raise RuntimeError(self.lib.bench_error().decode())
        self.output = np.empty((m, n), dtype=np.float32) if self.kind != 4 else np.empty(m * k // 256 * 292, dtype=np.uint8)

    def run(self) -> None:
        if self.lib.bench_run(self.context):
            raise RuntimeError(self.lib.bench_error().decode())

    def result(self) -> Any:
        if self.kind == 6:
            import torch

            self.lib.bench_output(self.context, self.output.ctypes.data, 0)
            self.lib.bench_state_output(self.context, self.state.ctypes.data)
            scores = (
                torch.frombuffer(bytearray(self.output.tobytes()), dtype=torch.bfloat16)
                .reshape(self.output.shape)
                .clone()
            )
            return scores, self.state.copy()
        self.lib.bench_output(self.context, self.output.ctypes.data, int(self.reference))
        return self.output.copy()

    def packed(self) -> Any:
        if self.kind not in (1, 3):
            raise ValueError("only Q4_K weights have this packed-input contract")
        weights = np.empty((self.a.shape[0], self.a.shape[1] // 256, 144), dtype=np.uint8)
        self.lib.bench_packed_weight(self.context, weights.ctypes.data)
        if self.kind == 1:
            return weights
        activation = np.empty((self.b.shape[1] // 256, 292), dtype=np.uint8)
        self.lib.bench_packed_activation(self.context, activation.ctypes.data)
        return weights, activation

    def measure(self, samples: int, warmup: int, cache: str) -> list[float]:
        min_ms = 0.05
        max_repeat = 65536
        repeat = self._repeat or 1
        for _ in range(warmup):
            if self.lib.bench_measure(self.context, repeat) < 0:
                raise RuntimeError(self.lib.bench_error().decode())
        eviction = np.empty(64 * 1024 * 1024, dtype=np.uint8) if cache == "flush" else None
        values: list[float] = []
        for _ in range(samples):
            if self._repeat is None:
                while True:
                    if eviction is not None:
                        eviction.fill(0)
                    elapsed = float(self.lib.bench_measure(self.context, repeat))
                    if elapsed < 0:
                        raise RuntimeError(self.lib.bench_error().decode())
                    if elapsed > 0 and elapsed * repeat >= min_ms:
                        self._repeat = repeat
                        break
                    if repeat >= max_repeat:
                        if elapsed <= 0:
                            raise RuntimeError("ggml timer returned non-positive duration")
                        self._repeat = repeat
                        break
                    repeat = min(
                        max_repeat,
                        repeat * 2 if elapsed <= 0 else max(repeat * 2, int(min_ms / elapsed) + 1),
                    )
            else:
                if eviction is not None:
                    eviction.fill(0)
                elapsed = float(self.lib.bench_measure(self.context, repeat))
                if elapsed < 0:
                    raise RuntimeError(self.lib.bench_error().decode())
                if elapsed <= 0:
                    raise RuntimeError("ggml timer returned non-positive duration")
            values.append(elapsed)
        return values

    def close(self) -> None:
        if not self._closed and self.context:
            self._closed = True
            self.lib.bench_destroy(self.context)
            self.context = None


def pack_q4(inputs, env, *, packed_activation: bool = False):
    required = ("ggml_source", "ggml_libraries")
    if any(k not in env.options for k in required):
        raise EnvironmentUnavailable("Q4_K workload input encoding requires ggml_source and ggml_libraries options")
    op = _GgmlOperator(
        "q4_dot" if packed_activation else "q4_projection",
        inputs,
        source=Path(env.options["ggml_source"]),
        libraries=Path(env.options["ggml_libraries"]),
        threads=env.threads,
        cxx=env.options.get("cxx", "c++"),
    )
    try:
        packed = op.packed()
        return packed if packed_activation else (packed, inputs[1])
    finally:
        op.close()


def cnnl(name, case, inputs, env):
    dev_str = env.device if env.device.startswith("mlu") else "mlu:0"
    dev_idx = int(dev_str.split(":", 1)[1]) if ":" in dev_str and dev_str.split(":", 1)[1].isdigit() else 0
    neuware = Path(env.options.get("neuware") or os.environ.get("NEUWARE_HOME") or "/usr/local/neuware")
    op = _CnnlOperator(name, inputs, dev_idx, neuware)
    return PreparedCall(
        op.run,
        op.result,
        close=op.close,
        native_measure=lambda settings: op.measure(samples=settings.samples, warmup=settings.warmup),
        device=f"mlu:{dev_idx}",
        timing="cnrt_notifier",
        metadata={
            **_host_env_metadata(op.compile_seconds),
            "scope_note": "Complete in-process CNNL call; descriptors and workspace allocation excluded",
        },
    )


def ggml(name, case, inputs, env, *, reference: bool = False):
    required = ("ggml_source", "ggml_libraries")
    missing = [key for key in required if key not in env.options]
    if missing:
        raise EnvironmentUnavailable("GGML requires environment options: " + ", ".join(missing))
    epsilon = 0.0
    call_inputs = inputs
    if name in ("weighted_rms_norm", "layer_norm"):
        x, *affine, inv, eps = inputs
        if inv != 1 / x.shape[-1]:
            raise ValueError("GGML normalization requires inverse feature count")
        epsilon = float(eps)
        call_inputs = (x, *affine)
    op = _GgmlOperator(
        name,
        call_inputs,
        source=Path(env.options["ggml_source"]),
        libraries=Path(env.options["ggml_libraries"]),
        threads=env.threads,
        cxx=env.options.get("cxx", "c++"),
        epsilon=epsilon,
        reference=reference,
    )
    metadata = {
        **_host_env_metadata(op.compile_seconds),
        "execution": (
            "prepared native graph plan and persistent threadpool"
            if name not in {"q4_dot_packed", "q8_quantize"}
            else "native quantization/dot primitive"
        ),
        "weights": (
            "preencoded Q6_K input bytes"
            if name == "q6_projection_packed"
            else "preencoded Q4_K input bytes"
            if name in {"q4_projection_packed", "q4_dot_packed"}
            else "Q4_K weights encoded once outside timing"
            if name.startswith("q4")
            else "f32"
        ),
        "activation_quantization": (
            "inside graph call"
            if name in {"q4_projection", "q4_projection_packed", "q6_projection_packed"}
            else "preencoded"
            if name == "q4_dot_packed"
            else "not applicable"
        ),
    }
    if name == "gated_delta":
        metadata.update(
            library="GGML CPU ggml_gated_delta_net",
            weights="not applicable",
            scope_note=(
                "BF16 inputs; FP32 conversion, grouped Q/K expansion, native recurrence, "
                "BF16 output conversion and final-state transpose all inside the graph call."
            ),
        )

    def measure(settings):
        metadata["cache_policy"] = "flush_cpu_64m" if settings.cache == "flush" else "warm"
        samples = op.measure(samples=settings.samples, warmup=settings.warmup, cache=settings.cache)
        if op._repeat and op._repeat > 1:
            metadata["timer_repeat"] = op._repeat
        return samples

    return PreparedCall(
        op.run,
        op.result,
        close=op.close,
        native_measure=measure,
        device="cpu",
        timing="cpu_native_monotonic",
        metadata=metadata,
    )
