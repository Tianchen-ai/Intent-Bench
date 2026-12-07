"""Declarative scoreboard candidate resolution and strongest-reference row builder."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

from compilerinfra_bench import (
    CandidateMeasurement,
    StrongestReferenceSelection,
    select_strongest_reference,
)

SCOREBOARD_FIELDS = (
    "device",
    "exit",
    "workload",
    "case",
    "mode",
    "v2_us",
    "reference",
    "reference_us",
    "reference_env",
    "ratio",
    "classification",
    "eager_reference",
    "eager_us",
    "inductor_status",
    "inductor_us",
    "inductor_note",
    "reason",
    "detail",
    "other_contract",
    "other_us",
    "default_v2_us",
    "before_v2_us",
    "before_reference_us",
    "v2_round_quartiles_us",
    "reference_round_quartiles_us",
    "v2_iqr_us",
    "reference_iqr_us",
    "ratio_low",
    "ratio_high",
    "median_only",
    "measurement_batch",
)


def infer_semantic_tier(mode: str, case_name: str) -> str:
    """Map scoreboard row mode / case to declarative `SemanticTier.tier`."""
    if case_name == "subnormal_ftz":
        return "subnormal_ftz"
    if "approximate_div" in mode or "fastmath<arcp,afn>" in mode or "归一化" in mode:
        return "approximate_div"
    if "SDPA" in mode or "afn" in mode:
        return "sdpa"
    return "default"


def scoreboard_candidates_for(
    workload_name: str,
    *,
    device_kind: str,
    tier: str = "default",
    case_name: str | None = None,
) -> list[dict[str, Any]]:
    """Return all declared same-device mature references for `workload_name` without per-workload hardcoding."""
    from .providers import providers
    from .registry import workloads

    wmap = workloads()
    decl = wmap.get(workload_name)
    tags = decl.tags if decl is not None and decl.tags else (workload_name,)
    prov = providers()
    candidates = prov.reference_candidates_for(
        tags,
        device_kind=device_kind,
        tier=tier,
        case_name=case_name,
    )
    seen = {c["implementation"] for c in candidates}
    claimed_for_tags = {claim.implementation for _, claim in prov.claims_for(tags)}
    registered_impls = decl.metadata.get("implementations", ()) if decl is not None else ()
    for impl_name in registered_impls:
        if (
            impl_name in seen
            or impl_name in claimed_for_tags
            or impl_name.startswith(("intent", "reference:", "oracle"))
        ):
            continue
        info = prov.describe_implementation(impl_name)
        if info is not None and device_kind in info.get("device_kinds", ()):
            candidates.append(
                {
                    "implementation": impl_name,
                    "provider": info["provider"],
                    "category": info.get("category", "library"),
                    "description": info.get("description", ""),
                }
            )
            seen.add(impl_name)
    return candidates


def format_scoreboard_row(
    selection: StrongestReferenceSelection,
    *,
    device: str,
    exit_name: str,
    workload: str,
    case: str,
    mode: str = "作者默认",
    batch: str = "r8-strongest-ref",
    previous: Mapping[str, Any] | None = None,
    reason: str = "",
    detail: str = "",
    other_contract: str = "",
    other_us: Any = "",
) -> dict[str, Any]:
    """Serialize a `StrongestReferenceSelection` into the standard scoreboard CSV schema."""
    prev = dict(previous) if previous else {}
    cls_zh = selection.classification_zh or "无有效对照"
    if selection.ratio is not None:
        med_only = "快" if selection.ratio < 0.95 else ("慢" if selection.ratio > 1.05 else "平")
    else:
        med_only = ""
    resolved_reason = reason
    resolved_detail = detail
    if selection.classification == "unpaired" and not resolved_reason and not resolved_detail:
        from .mlu_capabilities import infer_unpaired_capability_reason

        inferred = infer_unpaired_capability_reason(device=device, workload=workload, case=case)
        if inferred is not None:
            resolved_reason, resolved_detail = inferred
    return {
        "device": device,
        "exit": exit_name,
        "workload": workload,
        "case": case,
        "mode": mode,
        "v2_us": selection.v2_us,
        "reference": selection.reference,
        "reference_us": "" if selection.reference_us is None else selection.reference_us,
        "reference_env": device if selection.reference else "",
        "ratio": "" if selection.ratio is None else selection.ratio,
        "classification": cls_zh,
        "eager_reference": selection.eager_reference,
        "eager_us": "" if selection.eager_us is None else selection.eager_us,
        "inductor_status": selection.compiled_status,
        "inductor_us": "" if selection.compiled_us is None else selection.compiled_us,
        "inductor_note": selection.compiled_note,
        "reason": resolved_reason if selection.classification == "unpaired" else "",
        "detail": resolved_detail if selection.classification == "unpaired" else "",
        "other_contract": other_contract,
        "other_us": other_us,
        "default_v2_us": prev.get("default_v2_us") or selection.v2_us,
        "before_v2_us": prev.get("before_v2_us", ""),
        "before_reference_us": prev.get("before_reference_us", ""),
        "v2_round_quartiles_us": json.dumps(selection.v2_round_quartiles_us, separators=(",", ":")),
        "reference_round_quartiles_us": (
            json.dumps(selection.reference_round_quartiles_us, separators=(",", ":"))
            if selection.reference_round_quartiles_us
            else ""
        ),
        "v2_iqr_us": selection.v2_iqr_us,
        "reference_iqr_us": "" if selection.reference_iqr_us is None else selection.reference_iqr_us,
        "ratio_low": "" if selection.ratio_low is None else selection.ratio_low,
        "ratio_high": "" if selection.ratio_high is None else selection.ratio_high,
        "median_only": med_only,
        "measurement_batch": batch,
    }


def evaluate_scoreboard_row(
    v2_rounds_us: Sequence[Sequence[float]] | CandidateMeasurement,
    candidates: Sequence[CandidateMeasurement],
    *,
    device: str,
    exit_name: str,
    workload: str,
    case: str,
    mode: str = "作者默认",
    batch: str = "r8-strongest-ref",
    previous: Mapping[str, Any] | None = None,
    reason: str = "",
    detail: str = "",
    other_contract: str = "",
    other_us: Any = "",
) -> tuple[StrongestReferenceSelection, dict[str, Any]]:
    """Score recorded measurements, or historical sample arrays without timer metadata."""
    observed = isinstance(v2_rounds_us, CandidateMeasurement)
    sel = select_strongest_reference(
        v2_rounds_us.rounds_us if observed else v2_rounds_us,
        candidates,
        resolution=v2_rounds_us.timer_floor_us if observed else 0.0,
    )
    row = format_scoreboard_row(
        sel,
        device=device,
        exit_name=exit_name,
        workload=workload,
        case=case,
        mode=mode,
        batch=batch,
        previous=previous,
        reason=reason,
        detail=detail,
        other_contract=other_contract,
        other_us=other_us,
    )
    return sel, row


SCOREBOARD_README_START = "<!-- SCOREBOARD-SUMMARY:START -->"
SCOREBOARD_README_END = "<!-- SCOREBOARD-SUMMARY:END -->"
SCOREBOARD_INLINE_START = "<!-- SCOREBOARD-INLINE:START -->"
SCOREBOARD_INLINE_END = "<!-- SCOREBOARD-INLINE:END -->"

DEFAULT_CSV_URL = "https://github.com/Tianchen-ai/Intent-Bench/blob/main/results/v0.6/v0.6-semantics.csv"
DEFAULT_UNPAIRED_CSV_URL = "https://github.com/Tianchen-ai/Intent-Bench/blob/main/results/v0.6/v0.6-unpaired.csv"

INTENT_SCOREBOARD_TARGETS: tuple[str, ...] = (
    "README.md",
    "README.zh-CN.md",
    "doc/index.md",
    "doc/index.en.md",
    "doc/scoreboard.md",
    "doc/scoreboard.en.md",
    "doc/manual.zh.md",
    "doc/manual.en.md",
)

_EXIT_DISPLAY_META: tuple[tuple[str, str, str], ...] = (
    ("triton", "Triton", "RTX 5090 D"),
    ("cutile", "cuTile", "RTX 5090 D"),
    ("bangc", "BANG C", "MLU370"),
    ("mojo", "Mojo", "Xeon 8470Q"),
    ("weft", "Weft", "Xeon 8470Q"),
)

_DEVICE_DISPLAY_LABELS: dict[str, str] = {
    "5090d": "RTX 5090 D",
    "mlu370": "MLU370",
    "x86-mojo": "Xeon 8470Q",
    "x86-weft": "Xeon 8470Q",
    "sg2044": "SG2044",
    "rvv-v100": "SpacemiT V100",
    "k1": "SpacemiT K1",
    "k3-x100": "SpacemiT K3 (X100)",
    "k3-a100": "SpacemiT K3 (A100)",
}

_DEVICE_ORDER: tuple[str, ...] = (
    "5090d",
    "mlu370",
    "x86-mojo",
    "x86-weft",
    "sg2044",
    "rvv-v100",
    "k1",
    "k3-x100",
    "k3-a100",
)

_LEGACY_DEVICES: frozenset[str] = frozenset({"5090d", "mlu370", "x86-mojo", "x86-weft"})
_RISCV_DEVICES: tuple[str, ...] = ("sg2044", "rvv-v100", "k1", "k3-x100", "k3-a100")


def _order_devices(devices: Sequence[str] | Mapping[str, Any]) -> list[str]:
    present = list(devices)
    present_set = set(present)
    ordered = [dev for dev in _DEVICE_ORDER if dev in present_set]
    known = set(ordered)
    for dev in present:
        if dev not in known:
            ordered.append(dev)
            known.add(dev)
    return ordered


def _format_hardware_phrase(devices: Sequence[str], *, lang: str) -> str:
    dev_set = set(devices)
    items: list[str] = []
    if "5090d" in dev_set:
        items.append("RTX 5090 D")
    if "x86-mojo" in dev_set or "x86-weft" in dev_set:
        items.append("Xeon 8470Q")
    if "mlu370" in dev_set:
        items.append("MLU370")

    rv_present = [d for d in _RISCV_DEVICES if d in dev_set]
    if rv_present:
        rv_parts: list[str] = []
        if "sg2044" in dev_set:
            rv_parts.append("SG2044")
        spacemit_parts: list[str] = []
        if "rvv-v100" in dev_set:
            spacemit_parts.append("V100")
        if "k1" in dev_set:
            spacemit_parts.append("K1")
        if "k3-x100" in dev_set and "k3-a100" in dev_set:
            spacemit_parts.append("K3")
        elif "k3-x100" in dev_set:
            spacemit_parts.append("K3 (X100)")
        elif "k3-a100" in dev_set:
            spacemit_parts.append("K3 (A100)")
        if spacemit_parts:
            sep = " / " if lang == "zh" else "/"
            rv_parts.append("SpacemiT " + sep.join(spacemit_parts))
        if lang == "zh":
            items.append(f"RISC-V 平台（{'、'.join(rv_parts)}）")
        else:
            items.append(f"RISC-V targets ({', '.join(rv_parts)})")

    known = set(_DEVICE_ORDER)
    seen_extra: set[str] = set()
    for dev in devices:
        if dev not in known and dev not in seen_extra:
            items.append(_DEVICE_DISPLAY_LABELS.get(dev, dev))
            seen_extra.add(dev)

    if not items:
        return "RTX 5090 D、Xeon 8470Q 与 MLU370" if lang == "zh" else "RTX 5090 D, Xeon 8470Q, and MLU370"
    if lang == "zh":
        if len(items) == 1:
            return items[0]
        return "、".join(items[:-1]) + " 与 " + items[-1]
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]} and {items[1]}"
    return ", ".join(items[:-1]) + ", and " + items[-1]


def _format_unpaired_breakdown(unpaired_by_device: Mapping[str, int], *, lang: str) -> str:
    rv_set = set(_RISCV_DEVICES)
    grouped: dict[str, int] = {}
    for dev in _order_devices(unpaired_by_device):
        cnt = unpaired_by_device[dev]
        if cnt <= 0:
            continue
        label = "RISC-V" if dev in rv_set else _DEVICE_DISPLAY_LABELS.get(dev, dev)
        grouped[label] = grouped.get(label, 0) + cnt
    if lang == "zh":
        return "、".join(f"{label} {cnt} 项" for label, cnt in grouped.items())
    return ", ".join(f"{cnt} on {label}" for label, cnt in grouped.items())


def default_scoreboard_csv_path() -> Path:
    """Return the authoritative v0.6 scoreboard CSV path in an Intent-Bench checkout."""
    return Path(__file__).resolve().parents[2] / "results" / "v0.6" / "v0.6-semantics.csv"


def summarize_scoreboard_csv(csv_path: Path | str) -> dict[str, Any]:
    """Aggregate faster / tied / slower / unpaired counts from a scoreboard CSV."""
    with Path(csv_path).open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    by_exit: dict[str, dict[str, int]] = {}
    raw_by_exit_device: dict[str, dict[str, dict[str, int]]] = {}
    raw_unpaired_by_device: dict[str, int] = {}
    for row in rows:
        ex = row["exit"]
        dev = row.get("device", "")
        bucket = by_exit.setdefault(ex, {"快": 0, "平": 0, "慢": 0, "无有效对照": 0})
        dev_bucket = raw_by_exit_device.setdefault(ex, {}).setdefault(
            dev, {"快": 0, "平": 0, "慢": 0, "无有效对照": 0}
        )
        cls = row.get("classification", "")
        if cls in ("快", "平", "慢"):
            bucket[cls] += 1
            dev_bucket[cls] += 1
        else:
            bucket["无有效对照"] += 1
            dev_bucket["无有效对照"] += 1
            raw_unpaired_by_device[dev] = raw_unpaired_by_device.get(dev, 0) + 1
    by_exit_device = {
        ex: {dev: dev_map[dev] for dev in _order_devices(dev_map)}
        for ex, dev_map in raw_by_exit_device.items()
    }
    unpaired_by_device = {
        dev: raw_unpaired_by_device[dev]
        for dev in _order_devices(raw_unpaired_by_device)
        if raw_unpaired_by_device[dev] > 0
    }
    totals = {k: sum(b[k] for b in by_exit.values()) for k in ("快", "平", "慢", "无有效对照")}
    total_calls = sum(totals.values())
    paired_calls = totals["快"] + totals["平"] + totals["慢"]
    return {
        "total_calls": total_calls,
        "paired_calls": paired_calls,
        "totals": totals,
        "by_exit": by_exit,
        "by_exit_device": by_exit_device,
        "unpaired_by_device": unpaired_by_device,
    }


def _infer_target_lang(path: Path, text: str) -> str:
    if path.name.endswith(".en.md"):
        return "en"
    if path.name.endswith((".zh-CN.md", ".zh.md")):
        return "zh"
    if "Current five-exit same-semantics scoreboard" in text:
        return "en"
    if "当前五出口同语义计分板" in text:
        return "zh"
    first_heading = next((ln for ln in text.splitlines() if ln.startswith("#")), "")
    if any("\u4e00" <= ch <= "\u9fff" for ch in first_heading):
        return "zh"
    return "en"


def _resolve_target_md_link(path: Path, lang: str, explicit_md_link: str | None) -> tuple[str, bool]:
    if explicit_md_link is not None:
        return explicit_md_link, False
    if path.name.startswith("scoreboard."):
        return "", True
    parts = path.parts
    if "doc" in parts:
        idx = len(parts) - 1 - parts[::-1].index("doc")
        depth = len(parts) - 1 - idx - 1
        prefix = "../" * max(0, depth)
        return f"{prefix}scoreboard.md", False
    return ("doc/scoreboard.md" if lang == "zh" else "doc/scoreboard.en.md"), False


def render_inline_scoreboard_summary(
    summary: Mapping[str, Any],
    *,
    lang: str = "en",
    md_link: str = "scoreboard.md",
) -> str:
    """Render a compact one-sentence scoreboard summary for manual sections."""
    totals = summary["totals"]
    total_calls = summary["total_calls"]
    paired = summary["paired_calls"]
    fast, tied, slow, unp = totals["快"], totals["平"], totals["慢"], totals["无有效对照"]
    if lang == "zh":
        return (
            f"当前五出口同语义计分板覆盖 **{total_calls}** 个完整调用（**{paired}** 项同机同语义配对："
            f"**{fast} 快、{tied} 平、{slow} 慢**，另有 **{unp}** 项无同语义设备参照，主对照取同设备最快成熟实现）。"
            f"[逐项计时与设备]({md_link})"
        )
    return (
        f"The five-exit same-semantics scoreboard covers **{total_calls}** full calls (**{paired}** matched on the same device: "
        f"**{fast} faster, {tied} tied, {slow} slower**, plus **{unp}** without a same-semantics device reference, "
        f"benchmarked against the fastest mature same-device implementation). [Measurements and hardware]({md_link})"
    )


def render_readme_scoreboard_summary(
    summary: Mapping[str, Any],
    *,
    lang: str = "en",
    md_link: str = "doc/scoreboard.md",
    csv_link: str = DEFAULT_CSV_URL,
    unpaired_csv_link: str = DEFAULT_UNPAIRED_CSV_URL,
    self_page: bool = False,
) -> str:
    """Render the marked scoreboard summary paragraph and per-exit table for READMEs and site pages."""
    totals = summary["totals"]
    by_exit = summary["by_exit"]
    by_exit_device = summary.get("by_exit_device")
    total_calls = summary["total_calls"]
    paired = summary["paired_calls"]
    fast, tied, slow, unp = totals["快"], totals["平"], totals["慢"], totals["无有效对照"]

    has_extra_devices = bool(by_exit_device) and any(
        len(dev_map) > 1 or any(dev not in _LEGACY_DEVICES for dev in dev_map)
        for dev_map in by_exit_device.values()
    )

    ordered_exits = [m for m in _EXIT_DISPLAY_META if m[0] in by_exit]
    known = {m[0] for m in ordered_exits}
    for ex in by_exit:
        if ex not in known:
            ordered_exits.append((ex, ex, "—"))

    if has_extra_devices:
        present_devices: list[str] = []
        seen_devs: set[str] = set()
        for ex_key, _, _ in ordered_exits:
            for dev in _order_devices(by_exit_device.get(ex_key, ())):
                if dev not in seen_devs:
                    present_devices.append(dev)
                    seen_devs.add(dev)
        hw_phrase = _format_hardware_phrase(present_devices, lang=lang)
        raw_unp_by_dev = summary.get("unpaired_by_device")
        if raw_unp_by_dev is None:
            derived_unp: dict[str, int] = {}
            for dev_map in by_exit_device.values():
                for dev, bucket in dev_map.items():
                    if bucket.get("无有效对照", 0) > 0:
                        derived_unp[dev] = derived_unp.get(dev, 0) + bucket["无有效对照"]
            unp_by_dev: Mapping[str, int] = derived_unp
        else:
            unp_by_dev = {d: c for d, c in raw_unp_by_dev.items() if c > 0}
        only_mlu_unpaired = not unp_by_dev or set(unp_by_dev.keys()) <= {"mlu370"}
    else:
        hw_phrase = "RTX 5090 D、Xeon 8470Q 与 MLU370" if lang == "zh" else "RTX 5090 D, Xeon 8470Q, and MLU370"
        unp_by_dev = {}
        only_mlu_unpaired = True

    if lang == "zh":
        zh_after_hw = "" if hw_phrase.endswith("）") else " "
        lead = (
            f"在 {hw_phrase}{zh_after_hw}上，本计分板（[逐行 CSV]({csv_link}) · [无对照核查明细]({unpaired_csv_link})）覆盖 "
            if self_page
            else f"在 {hw_phrase}{zh_after_hw}上，[同语义计分板]({md_link})（[逐行 CSV]({csv_link})）覆盖 "
        )
        if only_mlu_unpaired:
            unpaired_clause = (
                f"另有 **{unp} 项**位于 MLU370，"
                "因 CNNL / `torch_mlu` 缺少 BF16、FP8、INT32 输出或设备端线性代数原语而无同语义设备对照"
            )
        else:
            breakdown = _format_unpaired_breakdown(unp_by_dev, lang="zh")
            unpaired_clause = (
                f"另有 **{unp} 项**因目标设备或成熟库缺少同语义原语/算子或候选超时而无同设备对照："
                f"{breakdown}，逐项原因见无对照核查明细"
            )
        tail = (
            "主对照统一取同设备上最快的成熟实现（包括 Inductor、库 kernel 与 eager），且候选与编译输出均须通过数值判据。"
            if self_page
            else (
                "主对照统一取同设备上最快的成熟实现（包括 Inductor、库 kernel 与 eager），且候选与编译输出均须通过数值判据；"
                f"逐项对比与回退说明见[计分板详情]({md_link})。"
            )
        )
        para = (
            lead
            + f"**{total_calls} 项完整调用**，其中 **{paired} 项**具有同设备、同数值口径参照："
            f"**{fast} 快、{tied} 平、{slow} 慢**（按三轮交错测量的四分位离散度判定；{unpaired_clause}）。"
            + tail
        )
        lines = [
            para,
            "",
            "| 出口 | 设备 | 快 | 平 | 慢 | 无有效对照 |",
            "|---|---|---:|---:|---:|---:|",
        ]
    else:
        lead = (
            f"Across {hw_phrase}, this same-semantics scoreboard "
            f"([per-row CSV]({csv_link}) · [unpaired audit CSV]({unpaired_csv_link})) evaluates "
            if self_page
            else f"Across {hw_phrase}, the [same-semantics scoreboard]({md_link}) ([per-row CSV]({csv_link})) evaluates "
        )
        if only_mlu_unpaired:
            unpaired_clause = (
                f"the remaining **{unp}** rows on MLU370 "
                "have no same-semantics device reference because CNNL/`torch_mlu` lacks BF16, FP8, INT32-output, or device linear-algebra primitives"
            )
        else:
            breakdown = _format_unpaired_breakdown(unp_by_dev, lang="en")
            unpaired_clause = (
                f"the remaining **{unp}** rows have no same-semantics device reference because target libraries "
                f"lack matching primitives or all CPU candidates timed out—{breakdown}; see the unpaired audit CSV"
            )
        tail = (
            "Each row's primary baseline is the fastest mature implementation available on the same device—including Inductor (`torch.compile`), "
            "library kernels, and eager execution—with every candidate required to pass the numerical criteria."
            if self_page
            else (
                "Each row's primary baseline is the fastest mature implementation available on the same device—including Inductor (`torch.compile`), "
                f"library kernels, and eager execution—with every candidate required to pass the numerical criteria; see the [scoreboard details]({md_link})."
            )
        )
        para = (
            lead
            + f"**{total_calls} complete calls**, of which **{paired}** "
            f"have a same-device reference under matching numerical semantics: **{fast} faster, {tied} tied, and {slow} slower** "
            f"(classified from the interquartile spread across three interleaved rounds; {unpaired_clause}). "
            + tail
        )
        lines = [
            para,
            "",
            "| Exit | Device | Faster | Tied | Slower | Unpaired |",
            "|---|---|---:|---:|---:|---:|",
        ]
    for ex_key, label, dev_label in ordered_exits:
        if has_extra_devices and ex_key in by_exit_device:
            dev_map = by_exit_device[ex_key]
            for dev_key in _order_devices(dev_map):
                b = dev_map[dev_key]
                row_dev_label = _DEVICE_DISPLAY_LABELS.get(dev_key, dev_key or dev_label)
                lines.append(
                    f"| {label} | {row_dev_label} | {b['快']} | {b['平']} | {b['慢']} | {b['无有效对照']} |"
                )
        else:
            b = by_exit[ex_key]
            lines.append(f"| {label} | {dev_label} | {b['快']} | {b['平']} | {b['慢']} | {b['无有效对照']} |")
    return "\n".join(lines)


def sync_readme_scoreboard_blocks(
    csv_path: Path | str,
    readme_paths: Sequence[Path | str],
    *,
    md_link: str | None = None,
    csv_link: str = DEFAULT_CSV_URL,
    unpaired_csv_link: str = DEFAULT_UNPAIRED_CSV_URL,
    check: bool = False,
) -> dict[str, Any]:
    """Refresh or check marked scoreboard summary blocks across READMEs, site homepages, and manuals."""
    summary = summarize_scoreboard_csv(csv_path)
    full_pattern = re.compile(
        re.escape(SCOREBOARD_README_START) + r".*?" + re.escape(SCOREBOARD_README_END),
        flags=re.DOTALL,
    )
    inline_pattern = re.compile(
        re.escape(SCOREBOARD_INLINE_START) + r".*?" + re.escape(SCOREBOARD_INLINE_END),
        flags=re.DOTALL,
    )
    updated: list[str] = []
    drifted: list[str] = []
    for raw_path in readme_paths:
        path = Path(raw_path)
        text = path.read_text(encoding="utf-8")
        has_full = bool(full_pattern.search(text))
        has_inline = bool(inline_pattern.search(text))
        if not has_full and not has_inline:
            raise ValueError(
                f"Missing {SCOREBOARD_README_START} or {SCOREBOARD_INLINE_START} markers in {path}"
            )
        lang = _infer_target_lang(path, text)
        resolved_md_link, self_page = _resolve_target_md_link(path, lang, md_link)
        new_text = text
        if has_full:
            block = (
                f"{SCOREBOARD_README_START}\n"
                + render_readme_scoreboard_summary(
                    summary,
                    lang=lang,
                    md_link=resolved_md_link,
                    csv_link=csv_link,
                    unpaired_csv_link=unpaired_csv_link,
                    self_page=self_page,
                )
                + f"\n{SCOREBOARD_README_END}"
            )
            new_text = full_pattern.sub(lambda _m: block, new_text, count=1)
        if has_inline:
            inline_block = (
                f"{SCOREBOARD_INLINE_START}"
                + render_inline_scoreboard_summary(
                    summary,
                    lang=lang,
                    md_link=resolved_md_link or "scoreboard.md",
                )
                + f"{SCOREBOARD_INLINE_END}"
            )
            new_text = inline_pattern.sub(lambda _m: inline_block, new_text, count=1)
        if new_text != text:
            if check:
                drifted.append(str(path))
            else:
                path.write_text(new_text, encoding="utf-8")
                updated.append(str(path))
    return {"summary": summary, "updated": updated, "drifted": drifted, "ok": not drifted}
