import csv
from pathlib import Path
import subprocess
import sys


def test_every_scoreboard_workload_is_registered():
    from intent_bench.registry import workloads
    from intent_bench.scoreboard import default_scoreboard_csv_path

    reg = workloads()
    csv_path = default_scoreboard_csv_path()
    assert csv_path.is_file()
    with csv_path.open(encoding="utf-8", newline="") as f:
        scoreboard_workloads = {row["workload"] for row in csv.DictReader(f)}
    missing = scoreboard_workloads - set(reg.keys())
    assert not missing, f"Unregistered scoreboard workloads: {sorted(missing)}"
    # Every registered workload comes from workloads/<domain>.py (no catalog.json / corpus_adapter),
    # and V1 (`intent:*`) is no longer a registered comparison target.
    for name, decl in reg.items():
        assert "corpus_adapter" not in decl.factory and "side_workload" not in decl.factory, name
        assert not any(impl.startswith("intent:") for impl in decl.metadata["implementations"]), name


def test_discovery_does_not_import_optional_sdks():
    script = """
import ast, pathlib, sys
import compilerinfra_bench
import intent_bench
from intent_bench.cli import main
main(['list', '--json'])
assert not set(('intent','intentdsl','torch','triton','cuda')) & sys.modules.keys()

# Skeleton package must have zero product imports; suite must not import compiler internals.
skeleton_root = pathlib.Path(compilerinfra_bench.__file__).resolve().parent
for path in skeleton_root.rglob('*.py'):
    for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
        if isinstance(node, ast.Import):
            mods = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            mods = [node.module]
        else:
            continue
        for mod in mods:
            assert not mod.startswith(('intent', 'intentdsl', 'intent_bench')), f'{path}: forbidden {mod}'

forbidden_prefixes = (
    'intent.', 'intentdsl.levels', 'intentdsl.exits', 'intentdsl.runtime', 'intentdsl.compiler',
)
suite_root = pathlib.Path(intent_bench.__file__).resolve().parent
for path in suite_root.rglob('*.py'):
    if 'references' in path.parts:
        continue
    for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
        if isinstance(node, ast.Import):
            mods = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            mods = [node.module]
        else:
            continue
        for mod in mods:
            assert not mod.startswith(forbidden_prefixes), f'{path}: forbidden private import {mod}'
"""
    subprocess.run([sys.executable, "-c", script], check=True, capture_output=True, text=True)


def test_multi_device_scoreboard_summary_and_v06_csv_integrity(tmp_path):
    from intent_bench.doc_sync import sync_bench_readmes
    from intent_bench.scoreboard import (
        DEFAULT_CSV_URL,
        SCOREBOARD_FIELDS,
        default_scoreboard_csv_path,
        render_readme_scoreboard_summary,
        summarize_scoreboard_csv,
    )

    def _write_csv(path: Path, entries: list[tuple[str, str, str]]) -> None:
        with path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(SCOREBOARD_FIELDS))
            writer.writeheader()
            for idx, (dev, ex, cls) in enumerate(entries):
                row = {k: "" for k in SCOREBOARD_FIELDS}
                row.update(device=dev, exit=ex, workload=f"w{idx}", case="author", mode="作者默认", v2_us="1.0", classification=cls)
                writer.writerow(row)

    # 1. Single-device legacy rendering remains unchanged (both CSV and synthetic summary without by_exit_device).
    legacy_csv = tmp_path / "legacy.csv"
    _write_csv(legacy_csv, [("5090d", "triton", "快"), ("mlu370", "bangc", "无有效对照"), ("x86-weft", "weft", "平")])
    legacy_sum = summarize_scoreboard_csv(legacy_csv)
    synthetic_sum = {k: legacy_sum[k] for k in ("total_calls", "paired_calls", "totals", "by_exit")}
    for lang in ("zh", "en"):
        rendered_csv = render_readme_scoreboard_summary(legacy_sum, lang=lang)
        rendered_syn = render_readme_scoreboard_summary(synthetic_sum, lang=lang)
        assert rendered_csv == rendered_syn
    zh_legacy = render_readme_scoreboard_summary(legacy_sum, lang="zh")
    en_legacy = render_readme_scoreboard_summary(legacy_sum, lang="en")
    assert "在 RTX 5090 D、Xeon 8470Q 与 MLU370 上，" in zh_legacy
    assert "另有 **1 项**位于 MLU370，因 CNNL / `torch_mlu`" in zh_legacy
    assert "Across RTX 5090 D, Xeon 8470Q, and MLU370," in en_legacy
    assert "the remaining **1** rows on MLU370" in en_legacy

    # 2. Multi-device weft CSV renders one row per (exit, device) in canonical order (+ unseen device preserved).
    multi_csv = tmp_path / "multi.csv"
    _write_csv(
        multi_csv,
        [
            ("k3-a100", "weft", "无有效对照"),
            ("custom-dev", "weft", "慢"),
            ("sg2044", "weft", "快"),
            ("x86-weft", "weft", "快"),
            ("mlu370", "bangc", "无有效对照"),
            ("5090d", "triton", "平"),
            ("k1", "weft", "平"),
        ],
    )
    multi_sum = summarize_scoreboard_csv(multi_csv)
    assert multi_sum["total_calls"] == 7
    assert multi_sum["paired_calls"] == 5
    assert multi_sum["totals"] == {"快": 2, "平": 2, "慢": 1, "无有效对照": 2}
    assert multi_sum["by_exit"]["weft"] == {"快": 2, "平": 1, "慢": 1, "无有效对照": 1}
    assert list(multi_sum["by_exit_device"]["weft"].keys()) == ["x86-weft", "sg2044", "k1", "k3-a100", "custom-dev"]
    assert list(multi_sum["unpaired_by_device"].items()) == [("mlu370", 1), ("k3-a100", 1)]

    zh_multi = render_readme_scoreboard_summary(multi_sum, lang="zh")
    en_multi = render_readme_scoreboard_summary(multi_sum, lang="en")
    table_rows_zh = [ln for ln in zh_multi.splitlines() if ln.startswith("| ") and not ln.startswith("| 出口")]
    assert table_rows_zh == [
        "| Triton | RTX 5090 D | 0 | 1 | 0 | 0 |",
        "| BANG C | MLU370 | 0 | 0 | 0 | 1 |",
        "| Weft | Xeon 8470Q | 1 | 0 | 0 | 0 |",
        "| Weft | SG2044 | 1 | 0 | 0 | 0 |",
        "| Weft | SpacemiT K1 | 0 | 1 | 0 | 0 |",
        "| Weft | SpacemiT K3 (A100) | 0 | 0 | 0 | 1 |",
        "| Weft | custom-dev | 0 | 0 | 1 | 0 |",
    ]
    assert "custom-dev" in zh_multi and "MLU370 1 项、RISC-V 1 项" in zh_multi
    assert "custom-dev" in en_multi and "1 on MLU370, 1 on RISC-V" in en_multi

    # 3. Real results/v0.6 CSV integrity and README sync check.
    sem_path = default_scoreboard_csv_path()
    res_dir = sem_path.parent
    bench_root = res_dir.parent.parent
    mil_path = res_dir / "v0.6-milestone.csv"
    unp_path = res_dir / "v0.6-unpaired.csv"
    riscv_devices = {"sg2044", "rvv-v100", "k1", "k3-x100", "k3-a100"}

    with sem_path.open(encoding="utf-8", newline="") as f:
        sem_rows = list(csv.DictReader(f))
    keys = [(r["device"], r["exit"], r["workload"], r["case"], r["mode"]) for r in sem_rows]
    assert len(keys) == len(set(keys)), "Duplicate keys in v0.6-semantics.csv"
    assert all(r["v2_us"].strip() != "" for r in sem_rows), "Empty v2_us in v0.6-semantics.csv"

    rv_sem = [r for r in sem_rows if r["device"] in riscv_devices]
    assert len(rv_sem) == 422

    with mil_path.open(encoding="utf-8", newline="") as f:
        mil_rows = list(csv.DictReader(f))
    rv_mil = [r for r in mil_rows if r["device"] in riscv_devices]
    assert len(rv_mil) == len(rv_sem)
    rv_mil_by_key = {(r["device"], r["exit"], r["workload"], r["case"]): r for r in rv_mil}
    assert len(rv_mil_by_key) == len(rv_mil)
    for srow in rv_sem:
        mrow = rv_mil_by_key[(srow["device"], srow["exit"], srow["workload"], srow["case"])]
        assert mrow["mode"] == "fpmath_mode=fast"
        assert mrow["v2_us"] == srow["v2_us"]
        assert mrow["baseline"] == srow["reference"]
        assert mrow["baseline_us"] == srow["reference_us"]
        assert mrow["reference_env"] == srow["reference_env"]
        assert mrow["ratio"] == srow["ratio"]
        assert mrow["classification"] == srow["classification"]

    rv_sem_unp = [r for r in rv_sem if r["classification"] == "无有效对照"]
    with unp_path.open(encoding="utf-8", newline="") as f:
        unp_rows = list(csv.DictReader(f))
    rv_unp = [r for r in unp_rows if r["device"] in riscv_devices]
    assert len(rv_unp) == len(rv_sem_unp) == 6
    rv_unp_by_key = {(r["device"], r["exit"], r["workload"], r["case"]): r for r in rv_unp}
    for srow in rv_sem_unp:
        assert srow["reason"] == "参照跑不了"
        assert srow["detail"].strip() != ""
        urow = rv_unp_by_key[(srow["device"], srow["exit"], srow["workload"], srow["case"])]
        assert urow["original_reason"] == "参照跑不了"
        assert urow["disposition"] == "参照跑不了"
        assert urow["reference"] == ""
        assert urow["original_evidence"].strip() != ""
        assert urow["detail"] == srow["detail"]

    sync_res = sync_bench_readmes(sem_path, bench_root, csv_link=DEFAULT_CSV_URL, check=True)
    assert sync_res["drifted"] == [], f"Drifted READMEs: {sync_res['drifted']}"
