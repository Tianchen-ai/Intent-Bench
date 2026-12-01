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
