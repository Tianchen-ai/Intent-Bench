"""Bench homepage scoreboard sync and public documentation legacy-phrase checks."""
from __future__ import annotations

from pathlib import Path
import re
from typing import Any, Sequence

BENCH_SCOREBOARD_LINKS: tuple[tuple[str, str], ...] = (
    ("README.md", "https://github.com/Tianchen-ai/Intent/blob/main/doc/scoreboard.md"),
    ("README.en.md", "https://github.com/Tianchen-ai/Intent/blob/main/doc/scoreboard.en.md"),
)

_FORBIDDEN_DOC_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bvenv-(?:gpu|weft)\b"), "split virtual-environment name (venv-gpu/venv-weft)"),
    (
        re.compile(r"separate\s+(?:virtual\s+)?environments", re.IGNORECASE),
        "split virtual-environment requirement",
    ),
    (re.compile(r"不同虚拟环境"), "split virtual-environment requirement (zh)"),
    (re.compile(r"@triton\.jit\s*\(\s*model\s*=\s*['\"]weft['\"]"), "legacy @triton.jit(model='weft')"),
    (re.compile(r"\btriton\.kernels\.weft\b"), "legacy triton.kernels.weft namespace"),
    (re.compile(r"\btriton\.__weft_version__\b"), "legacy triton.__weft_version__ attribute"),
    (re.compile(r"\btriton==3\.8\.0\+weft"), "legacy triton==3.8.0+weft package name"),
)

_WEFT_ONLY_FORBIDDEN_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"^\s*import\s+triton(?:\.language)?\b"), "legacy `import triton` used as Weft"),
    (re.compile(r"\bpip\s+install\s+\./triton-\*\.whl\b"), "legacy ./triton-*.whl wheel install"),
)


def default_bench_root() -> Path | None:
    cand = Path(__file__).resolve().parents[2]
    if (cand / "README.md").is_file() and (cand / "results" / "v0.6").is_dir():
        return cand
    return None


def default_weft_root(intent_root: Path | None, bench_root: Path | None) -> Path | None:
    candidates: list[Path] = []
    if bench_root is not None:
        candidates.append(bench_root.parent / "triton-weft")
    if intent_root is not None:
        candidates.extend([intent_root.parent / "triton-weft", intent_root.parent.parent.parent / "triton-weft"])
    for cand in candidates:
        if (cand / "README.md").is_file() and (cand / "third_party" / "weft").is_dir():
            return cand
    return None


def sync_bench_readmes(
    csv_path: Path | str,
    bench_root: Path,
    *,
    csv_link: str,
    check: bool = False,
) -> dict[str, list[str]]:
    from .scoreboard import sync_readme_scoreboard_blocks

    updated: list[str] = []
    drifted: list[str] = []
    for rel, md_link in BENCH_SCOREBOARD_LINKS:
        target = bench_root / rel
        if not target.is_file():
            continue
        res = sync_readme_scoreboard_blocks(
            csv_path,
            [target],
            md_link=md_link,
            csv_link=csv_link,
            check=check,
        )
        updated.extend(res["updated"])
        drifted.extend(res["drifted"])
    return {"updated": updated, "drifted": drifted}


def _iter_public_markdown(root: Path, *, is_intent: bool = False, is_weft: bool = False) -> list[Path]:
    files: list[Path] = []
    for p in sorted(root.glob("README*.md")):
        if p.is_file():
            files.append(p)
    if is_intent and (root / "doc").is_dir():
        for p in sorted((root / "doc").rglob("*.md")):
            rel_parts = p.relative_to(root / "doc").parts
            if rel_parts and rel_parts[0] == "v1":
                continue
            if "paper-results" in p.name:
                continue
            files.append(p)
    elif not is_weft and (root / "docs").is_dir():
        files.extend(sorted((root / "docs").rglob("*.md")))
    return files


def check_legacy_doc_phrases(
    *,
    intent_root: Path | None = None,
    bench_root: Path | None = None,
    weft_root: Path | None = None,
    extra_files: Sequence[Path] = (),
) -> list[dict[str, Any]]:
    violations: list[dict[str, Any]] = []
    scan_plan: list[tuple[Path, bool]] = []
    seen: set[Path] = set()

    if intent_root is not None and intent_root.is_dir():
        for p in _iter_public_markdown(intent_root, is_intent=True):
            rp = p.resolve()
            if rp not in seen:
                seen.add(rp)
                scan_plan.append((p, False))
    if bench_root is not None and bench_root.is_dir():
        for p in _iter_public_markdown(bench_root):
            rp = p.resolve()
            if rp not in seen:
                seen.add(rp)
                scan_plan.append((p, False))
    if weft_root is not None and weft_root.is_dir():
        for p in _iter_public_markdown(weft_root, is_weft=True):
            rp = p.resolve()
            if rp not in seen:
                seen.add(rp)
                scan_plan.append((p, True))
    for p in extra_files:
        rp = Path(p).resolve()
        if rp.is_file() and rp not in seen:
            seen.add(rp)
            scan_plan.append((Path(p), False))

    for path, is_weft in scan_plan:
        patterns = _FORBIDDEN_DOC_PATTERNS + (_WEFT_ONLY_FORBIDDEN_PATTERNS if is_weft else ())
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            for regex, reason in patterns:
                if regex.search(line):
                    violations.append(
                        {
                            "file": str(path),
                            "line": lineno,
                            "reason": reason,
                            "snippet": line.strip(),
                        }
                    )
    return violations
