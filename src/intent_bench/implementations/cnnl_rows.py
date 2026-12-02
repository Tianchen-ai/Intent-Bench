"""Bind the CNNL softmax and weighted RMSNorm library entries to one queue."""

import ctypes as C


class RowOperator:
    def __init__(self, name, args, stream):
        import torch

        self.lib = C.CDLL("libcnnl.so")
        self.handle = C.c_void_p()
        self.descs = []
        self.owners = list(args)
        self.check("cnnlCreate", C.byref(self.handle))
        try:
            self.check("cnnlSetQueue", self.handle, C.c_void_p(stream.mlu_stream))
            x = args[0]
            self.out = torch.empty_like(x)

            def desc(shape, dtype):
                d = C.c_void_p()
                self.check("cnnlCreateTensorDescriptor", C.byref(d))
                self.descs.append(d)
                code = {torch.float16: 1, torch.float32: 2}[dtype]
                self.check(
                    "cnnlSetTensorDescriptor",
                    d,
                    4,
                    code,
                    len(shape),
                    (C.c_int * len(shape))(*shape),
                )
                return d

            ptr = lambda v: C.c_void_p(v.data_ptr())
            m, n = x.shape
            if name == "softmax":
                d = desc((m, 1, n), x.dtype)
                self.api = "cnnlSoftmaxForward"
                self.args = (self.handle, 1, 2, None, d, ptr(x), None, d, ptr(self.out))
            else:
                _, gain, inv, eps = args
                if inv != 1 / n:
                    raise ValueError(
                        "CNNL RMSNorm requires reciprocal normalization width"
                    )
                d, scale, stats = (
                    desc((m, n), x.dtype),
                    desc((n,), gain.dtype),
                    desc((m,), torch.float32),
                )
                size = C.c_size_t()
                self.check(
                    "cnnlGetRmsNormOpWorkspaceSize", self.handle, 1, d, C.byref(size)
                )
                workspace = torch.empty(size.value, dtype=torch.uint8, device=x.device)
                rms = torch.empty(m, dtype=torch.float32, device=x.device)
                self.owners.extend((workspace, rms))
                self.api = "cnnlRmsNormForward"
                self.args = (
                    self.handle,
                    1,
                    d,
                    ptr(x),
                    scale,
                    ptr(gain),
                    None,
                    C.c_float(eps),
                    ptr(workspace),
                    size,
                    d,
                    ptr(self.out),
                    stats,
                    ptr(rms),
                )
        except BaseException:
            self.close()
            raise

    def check(self, name, *args):
        status = getattr(self.lib, name)(*args)
        if status:
            self.lib.cnnlGetErrorString.restype = C.c_char_p
            raise RuntimeError(
                f"{name}: {self.lib.cnnlGetErrorString(status).decode()} ({status})"
            )

    def launch(self):
        self.check(self.api, *self.args)

    def close(self):
        for d in self.descs:
            self.lib.cnnlDestroyTensorDescriptor(d)
        self.lib.cnnlDestroy(self.handle)


class MoeExpertProjectionOperator:
    """CNNL UINT16 gather + native BF16 MatMul + raw integer scatter for `moe_expert_projection`."""

    def __init__(self, args, stream, *, compiled_lib=None):
        import os
        from pathlib import Path
        import shlex
        import torch

        from ..model import EnvironmentUnavailable
        from .native_libraries import _compile_shared_library

        x, offsets, routes, weights = args
        if x.dtype != torch.bfloat16 or weights.dtype != torch.bfloat16:
            raise ValueError("MoeExpertProjectionOperator requires bfloat16 activations and weights")

        x_c = x if x.is_contiguous() else x.contiguous()
        weights_c = weights if weights.is_contiguous() else weights.contiguous()
        routes_i32 = routes.to(torch.int32).contiguous()
        tokens, hidden = x_c.shape
        experts, out_dim, w_hidden = weights_c.shape
        if w_hidden != hidden:
            raise ValueError("expert weights hidden dimension mismatch")
        total_routes = routes_i32.numel()
        top_k = total_routes // tokens

        if compiled_lib is not None:
            self.lib = compiled_lib
            self.compile_seconds = 0.0
        else:
            neuware = Path(os.environ.get("NEUWARE_HOME", "/usr/local/neuware"))
            cnnl_hdr = neuware / "include" / "cnnl.h"
            cnrt_so = neuware / "lib64" / "libcnrt.so"
            if not cnnl_hdr.is_file() or not cnrt_so.is_file():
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
            self.lib, self.compile_seconds = _compile_shared_library(src, cmd, "cnnl_ops")

        self.lib.moe_projection_create.argtypes = [
            C.POINTER(C.c_void_p),
            C.c_void_p,
            C.c_int,
            C.c_int,
            C.c_int,
            C.c_int,
            C.c_int,
            C.POINTER(C.c_int),
        ]
        self.lib.moe_projection_create.restype = C.c_int
        self.lib.moe_projection_run.argtypes = [
            C.c_void_p,
            C.c_void_p,
            C.c_void_p,
            C.c_void_p,
            C.c_void_p,
            C.c_void_p,
        ]
        self.lib.moe_projection_run.restype = C.c_int
        self.lib.moe_projection_destroy.argtypes = [C.c_void_p]
        self.lib.moe_projection_destroy.restype = None
        self.lib.cnnlGetErrorString.argtypes = [C.c_int]
        self.lib.cnnlGetErrorString.restype = C.c_char_p

        bounds = [int(v) for v in offsets.detach().cpu().tolist()]
        if len(bounds) != experts + 1:
            raise ValueError("offsets length must equal experts + 1")
        host_offsets = (C.c_int * len(bounds))(*bounds)
        queue_ptr = C.c_void_p(getattr(stream, "mlu_stream", 1) or 1)

        self.context = C.c_void_p()
        status = self.lib.moe_projection_create(
            C.byref(self.context),
            queue_ptr,
            tokens,
            hidden,
            out_dim,
            experts,
            total_routes,
            host_offsets,
        )
        if status != 0:
            msg = self.lib.cnnlGetErrorString(status).decode("utf-8", errors="replace")
            raise RuntimeError(f"moe_projection_create: {msg} ({status})")

        out_word = torch.int32 if (out_dim % 2 == 0) else torch.int16
        out_cols = out_dim // 2 if out_word is torch.int32 else out_dim

        self._top_k = top_k
        self._total_routes = total_routes
        self._out_cols = out_cols
        self._x = x_c
        self._routes_i32 = routes_i32
        self._weights = weights_c
        self._token_ids = torch.empty((total_routes,), dtype=torch.int32, device=x_c.device)
        self._x_routed_i16 = torch.empty((total_routes, hidden), dtype=torch.int16, device=x_c.device)
        self._proj_bits = torch.empty((total_routes, out_cols), dtype=out_word, device=x_c.device)
        self._out_bits = torch.empty((total_routes, out_cols), dtype=out_word, device=x_c.device)
        self.out = self._out_bits.view(torch.bfloat16).view(tokens, top_k, out_dim)
        self.owners = [
            x_c,
            offsets,
            routes_i32,
            weights_c,
            self._token_ids,
            self._x_routed_i16,
            self._proj_bits,
            self._out_bits,
        ]
        self.api = "cnnlEmbeddingForward_v2+cnnlMatMul_v2+scatter"

    def launch(self):
        import torch

        torch.div(self._routes_i32, self._top_k, rounding_mode="floor", out=self._token_ids)
        status = self.lib.moe_projection_run(
            self.context,
            C.c_void_p(self._x.data_ptr()),
            C.c_void_p(self._token_ids.data_ptr()),
            C.c_void_p(self._weights.data_ptr()),
            C.c_void_p(self._x_routed_i16.data_ptr()),
            C.c_void_p(self._proj_bits.data_ptr()),
        )
        if status != 0:
            msg = self.lib.cnnlGetErrorString(status).decode("utf-8", errors="replace")
            raise RuntimeError(f"moe_projection_run: {msg} ({status})")
        if self._total_routes > 0 and self._out_cols > 0:
            routes_i64 = self._routes_i32.to(torch.int64)
            self._out_bits.scatter_(
                0,
                routes_i64.unsqueeze(1).expand(self._total_routes, self._out_cols),
                self._proj_bits,
            )

    def result_cpu(self):
        import torch

        return (
            self._out_bits.detach()
            .cpu()
            .view(torch.bfloat16)
            .view(self.out.shape)
        )

    def close(self):
        if getattr(self, "context", None) and self.context.value:
            self.lib.moe_projection_destroy(self.context)
            self.context = C.c_void_p()
