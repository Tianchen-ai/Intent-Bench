import ctypes
import ctypes.util
import os

import numpy as np
import pytest

from intent_bench.references.quantization import q8_records
from intent_bench.workloads.weft import q4_projection_reference


@pytest.fixture
def ggml_blocks():
    library = os.getenv("GGML_BASE_LIBRARY") or ctypes.util.find_library("ggml-base")
    if not library:
        pytest.skip("requires GGML's quantize_row_q8_K_ref")
    encode = ctypes.CDLL(library).quantize_row_q8_K_ref
    encode.argtypes = (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64)
    encode.restype = None
    x = np.random.default_rng(713).normal(size=(20, 256)).astype("float32")
    x[0] = -0.0
    for i, first in enumerate((127.0, -127.0), 1):
        x[i, :6] = [first, -first, 0.5, -0.5, 1.5, -1.5]
    # GGML leaves bsums untouched in an all-zero record.
    reference = np.zeros((len(x), 292), dtype=np.uint8)
    encode(x.ctypes.data, reference.ctypes.data, x.size)
    return x, reference


def test_q8_bytes_against_ggml(ggml_blocks):
    x, reference = ggml_blocks
    np.testing.assert_array_equal(q8_records(x), reference)


def test_q4_projection_public_entry_matches_ggml(ggml_blocks):
    intentdsl = pytest.importorskip("intentdsl")
    try:
        intentdsl.library_path()
    except FileNotFoundError:
        pytest.skip("requires an installed IntentDSL compiler library")
    from intent_bench.intent_examples import load_intent_examples

    x, _ = ggml_blocks
    rng = np.random.default_rng(713)
    n, g = 4, len(x)
    records = np.zeros((n, g, 144), dtype=np.uint8)
    records[..., :2] = np.array([0.25], dtype="<f2").view(np.uint8)
    records[..., 2:4] = np.array([0.125], dtype="<f2").view(np.uint8)
    records[..., 4:] = rng.integers(0, 256, size=(n, g, 140), dtype=np.uint8)

    expected = q4_projection_reference(records, x, fp64=True).astype(np.float32)
    q4_proj = load_intent_examples().q4_projection

    tested = 0
    for backend in ("weft", "mojo"):
        doc = intentdsl.doctor(backend=backend)
        if backend not in doc.get("ready_backends", ()):
            continue
        actual = intentdsl.jit(q4_proj, backend=backend).run(records, x)
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-4)
        tested += 1
    if tested == 0:
        pytest.skip("requires a ready CPU backend (weft or mojo)")
