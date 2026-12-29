#!/usr/bin/env python3
"""Compact best-per-context needle report table (owner format, 2026-12-29).

For each context length only the best thinking-level arm is reported; the
worst level is discarded. Miss rate = missed / expected. Stdlib only.
"""
from decimal import Decimal, ROUND_HALF_UP

TABLE_HEADER = "| Context | Best effort | Recall | Missed | Miss rate | Elapsed | Result |"
TABLE_SEP = "|---|---|---:|---:|---:|---:|---|"


def _best_level(levels):
    """Highest recall wins; ties keep the first listed level; None recall = -1."""
    best_lv = None
    best_key = 0
    for lv, d in levels.items():
        rec = d.get("recall")
        key = rec if isinstance(rec, (int, float)) else -1
        if best_lv is None or key > best_key:
            best_lv, best_key = lv, key
    return best_lv


def _elapsed_by_effort(arms):
    out = {}
    for arm in arms or []:
        eff = arm.get("effort")
        t = (arm.get("timing") or {}).get("total_s")
        if eff is not None and isinstance(t, (int, float)):
            out[eff] = t
    return out


def best_arm_row(label, summary):
    """Build one report row from a needles-v2 sweep summary."""
    levels = summary.get("levels") or {}
    lv = _best_level(levels)
    if lv is None:
        arm = summary.get("arm") or {}
        g = arm.get("grade") or {}
        t = (arm.get("timing") or {}).get("total_s")
        rec = g.get("strict_recall")
        n = g.get("n_expected")
        missed = n - rec if isinstance(rec, int) and isinstance(n, int) else None
        rate = (missed / n) if missed is not None and n else None
        return {"context": label, "effort": summary.get("reasoning_effort") or "—",
                "recall": rec, "expected": n, "missed": missed,
                "miss_rate": rate, "elapsed_s": t,
                "result": g.get("verdict") or ("PASS" if summary.get("ok") else "FAIL")}
    d = levels[lv]
    rec = d.get("recall")
    n = d.get("n_expected")
    missed = n - rec if isinstance(rec, int) and isinstance(n, int) else None
    rate = (missed / n) if missed is not None and n else None
    elapsed = d.get("elapsed_s")
    if elapsed is None:
        elapsed = _elapsed_by_effort(summary.get("arms") or []).get(lv)
    return {"context": label, "effort": lv, "recall": rec, "expected": n,
            "missed": missed, "miss_rate": rate, "elapsed_s": elapsed,
            "result": d.get("verdict") or ("PASS" if d.get("exit") == 0 else "FAIL")}


def format_best_table(rows):
    """Render rows in the owner's markdown table format."""
    lines = [TABLE_HEADER, TABLE_SEP]
    for r in rows:
        rec, n = r.get("recall"), r.get("expected")
        if isinstance(rec, int) and isinstance(n, int):
            recall_s = f"{rec}/{n}"
        else:
            recall_s = "—"
        missed = r.get("missed")
        if missed is None:
            missed_s = miss_s = "—"
        else:
            missed_s = str(missed)
            pct = (Decimal(missed) * 100 / Decimal(n)).quantize(
                Decimal("0.01"), rounding=ROUND_HALF_UP)
            miss_s = f"{pct}%"
        t = r.get("elapsed_s")
        elapsed_s = f"{t:.1f} s" if isinstance(t, (int, float)) else "—"
        lines.append(f"| {r.get('context')} | {r.get('effort')} | {recall_s} | "
                     f"{missed_s} | {miss_s} | {elapsed_s} | {r.get('result')} |")
    return "\n".join(lines)
