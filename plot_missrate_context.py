#!/usr/bin/env python3
"""Plot needle miss rate vs context length, one curve per reasoning effort.

Inputs are needle result JSONs from the suite (single-arm `*.json` with an
`arm` grade block, or effort-sweep JSONs with a `levels` block). X axis is a
base-2 log scale over context length. A run that executed but produced no
scored result (empty content / unscored / truncated-only) is plotted as a
100% miss sample with a hollow marker and connected to the curve. A context
that did not run is classified "not run" and omitted — no point and no curve
segment for it. The fixed 8K-384K axis still shows every tick.

Every panel carries provenance: engine name, source, release commit hash;
serving GPU type and VRAM size; driver version; CUDA / ROCm / oneAPI version.
These come from CLI flags (or --meta-json / results_dir/meta.json). Missing
fields render as "not recorded" so a gap in provenance is visible.

Usage:
  python3 plot_missrate_context.py \
    --series "Qwen3.8-27B TP2 MTP=/path/qwen38-*.json" \
    --engine-name "vLLM 0.36.0rc1.dev715" \
    --engine-source "https://github.com/vllm-project/vllm" \
    --engine-commit "478fca96c" \
    --gpu-type "NVIDIA GB10" --vram "100805 MiB unified" \
    --driver "620.73.04" --cuda "13.0" \
    --out missrate.png
"""
import argparse
import glob
import json
import math
import os
import re
from decimal import Decimal, ROUND_HALF_UP

N_EXPECT = {8: 64, 16: 128, 32: 256, 64: 512, 128: 1024, 192: 1536, 256: 2048, 384: 3072}
AXIS_CONTEXTS = [8, 16, 32, 64, 128, 192, 256, 384]
CTX_RE = re.compile(
    r"-(8k|16k|32k|64k|128k|192k|256k|384k)(?:-([a-z0-9_]+)){0,4}\.json$"
)
GRADE_RE = re.compile(
    r"-(8k|16k|32k|64k|128k|192k|256k|384k)\.([a-z0-9_]+)\.grade\.json$"
)
EFFORT_ORDER = ["off", "minimal", "low", "medium", "high", "xhigh", "max"]
COLORS = {
    "off": (120, 120, 120),
    "minimal": (160, 160, 160),
    "low": (0, 150, 136),
    "medium": (31, 119, 180),
    "high": (44, 160, 44),
    "xhigh": (230, 85, 13),
    "max": (148, 103, 189),
}
FONT_DIR = "/usr/share/fonts/truetype/dejavu"
META_FIELDS = ("engine_name", "engine_source", "engine_commit",
               "gpu_type", "gpu_vram", "driver", "cuda", "rocm", "oneapi")
PLOT_NOTE = ("Miss rate = missed/expected. Hollow = run with no result "
             "(100% miss) or * truncated partial. Not run = omitted "
             "(no data point). X-axis fixed 8K-384K.")


def _meta_get(meta, key):
    """Flat metadata key with common aliases; None -> 'not recorded'."""
    val = None
    if isinstance(meta, dict):
        val = meta.get(key)
        if val is None and key == "gpu_vram":
            val = meta.get("vram")
        if val is None and key == "engine_commit":
            val = (meta.get("engine") or {}).get("commit") if isinstance(meta.get("engine"), dict) else None
        if val is None and key == "engine_name" and isinstance(meta.get("engine"), dict):
            val = meta["engine"].get("name")
        if val is None and key == "engine_source" and isinstance(meta.get("engine"), dict):
            val = meta["engine"].get("source")
        if val is None and key == "engine_commit" and isinstance(meta.get("engine"), dict):
            val = meta["engine"].get("commit")
    return str(val).strip() if val not in (None, "") else "not recorded"


def meta_lines(meta):
    """Return the two provenance lines drawn on every plot panel.

    Line 1: engine name, source, release commit hash.
    Line 2: serving GPU type, VRAM size, driver version, CUDA/ROCm/oneAPI version.
    Missing fields are explicitly 'not recorded' (never silently omitted).
    """
    meta = meta or {}
    engine = (f"Engine: {_meta_get(meta, 'engine_name')} · "
              f"source: {_meta_get(meta, 'engine_source')} · "
              f"release commit: {_meta_get(meta, 'engine_commit')}")
    runtimes = []
    for key, label in (("cuda", "CUDA"), ("rocm", "ROCm"), ("oneapi", "oneAPI")):
        v = _meta_get(meta, key)
        if v != "not recorded":
            runtimes.append(f"{label} {v}")
    runtime_txt = " / ".join(runtimes) if runtimes else "CUDA/ROCm/oneAPI: not recorded"
    host = (f"Serving: {_meta_get(meta, 'gpu_type')} · "
            f"VRAM: {_meta_get(meta, 'gpu_vram')} · "
            f"driver: {_meta_get(meta, 'driver')} · {runtime_txt}")
    return [engine, host]


def _wrap_text(draw, text, font, max_width):
    """Greedy word wrap for a PIL draw object."""
    lines, cur = [], ""
    for word in text.split(" "):
        cand = (cur + " " + word).strip()
        if cur and draw.textlength(cand, font=font) > max_width:
            lines.append(cur)
            cur = word
        else:
            cur = cand
    if cur:
        lines.append(cur)
    return lines


def _miss_pct(recall, expected):
    if recall is None or not expected:
        return 100.0
    return (expected - recall) / expected * 100.0


def _corpus_path(corpus_name):
    candidates = [corpus_name,
                  os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               "corpora", os.path.basename(corpus_name))]
    for p in candidates:
        if os.path.exists(p):
            return p
    return None


def _partial_truncated(path, d, ctx, expected):
    """Unique-correct recall from answer.txt for a truncated arm, or None."""
    arm = d.get("arm") or {}
    if arm.get("fatal") != "truncated":
        return None
    ans_path = path[:-5] + ".answer.txt"
    if not os.path.exists(ans_path):
        return None
    corpus_name = d.get("corpus")
    if not corpus_name:
        test = d.get("test")
        if test:
            try:
                import test_needles_v2 as v2
                meta = v2.NAMED_TESTS.get(test) or {}
                corpus_name = meta.get("subset_corpus") or meta.get("corpus")
            except Exception:
                pass
    if not corpus_name:
        return None
    cpath = _corpus_path(corpus_name)
    if not cpath:
        return None
    try:
        with open(cpath, encoding="utf-8") as fh:
            needles = json.load(fh).get("needles", [])
        keys = {n["word"]: int(n["value"]) for n in needles}
        if not keys:
            return None
        correct = set()
        line_re = re.compile(r"^\s*([A-Za-z0-9_-]+)\s*:\s*(\d{5})\s*$")
        with open(ans_path, encoding="utf-8") as fh:
            for line in fh:
                m = line_re.match(line)
                if m and keys.get(m.group(1)) == int(m.group(2)):
                    correct.add(m.group(1))
        return len(correct), len(keys)
    except Exception:
        return None


def _ctx_from_label(label):
    """Parse a ladder run label ('8K', '128K') into the plot context key."""
    if not isinstance(label, str):
        return None
    s = label.strip().upper()
    if s.endswith("K"):
        s = s[:-1]
    try:
        ctx = int(float(s))
    except ValueError:
        return None
    return ctx if ctx in AXIS_CONTEXTS else None


def _ladder_efforts(ladder, series):
    """Effort names for a ladder's run-without-result samples."""
    raw = ladder.get("effort_list")
    if isinstance(raw, str):
        names = [x.strip() for x in raw.split(",") if x.strip()]
        if names:
            return names
    if isinstance(raw, list):
        names = [str(x).strip() for x in raw if str(x).strip()]
        if names:
            return names
    if series:
        return list(series.keys())
    return ["no result"]


def series_points(series, effort):
    """Measured points for one effort, sorted by context; absent rungs omitted.

    A point present in the series (including a 100% miss point from a run with
    no scored result) is kept and connected. A context with no point is a test
    that did not run and is omitted — never synthesized as NA/100%.
    """
    real = {p[0]: p for p in series.get(effort, [])}
    return [(ctx, real[ctx][1],
             bool(real[ctx][2]) if len(real[ctx]) > 2 else False)
            for ctx in sorted(real) if ctx in AXIS_CONTEXTS]


def collect_series(pattern):
    """Return {effort: [(context_k, miss_pct, partial), ...]} sorted by context."""
    out = {}
    ladder = None
    for path in sorted(glob.glob(pattern)):
        base = os.path.basename(path)
        if base == "ladder.json":
            try:
                with open(path, encoding="utf-8") as fh:
                    d = json.load(fh)
                if isinstance(d, dict):
                    ladder = d
            except Exception:
                pass
            continue
        m = CTX_RE.search(base)
        gm = GRADE_RE.search(base)
        if not m and not gm:
            continue
        mm = m or gm
        assert mm is not None
        ctx = int(mm.group(1)[:-1])
        try:
            with open(path, encoding="utf-8") as fh:
                d = json.load(fh)
        except Exception:
            continue
        levels = d.get("levels")
        if isinstance(levels, dict) and levels:
            for lv, r in levels.items():
                n = r.get("n_expected") or N_EXPECT.get(ctx)
                out.setdefault(lv, []).append(
                    (ctx, _miss_pct(r.get("recall"), n), False))
            continue
        if d.get("arm") is None:
            # Per-effort grade written before the runner could assemble the
            # aggregate result JSON (e.g. interrupted during the last arm).
            # Recover the measured arm so a completed point is never dropped.
            if not gm:
                continue
            ctx = int(gm.group(1)[:-1])
            effort = gm.group(2)
            rec = d.get("recall_content_only")
            if rec is None:
                rec = d.get("strict_recall")
            n = d.get("n_expected") or N_EXPECT.get(ctx)
            partial = d.get("finish_reason") == "length"
            out.setdefault(effort, []).append(
                (ctx, _miss_pct(rec, n), partial))
            continue
        effort = (m.group(2) if m else None) or d.get("reasoning_effort") or "default"
        g = (d.get("arm") or {}).get("grade") or {}
        n = g.get("n_expected") or N_EXPECT.get(ctx)
        rec = g.get("strict_recall")
        partial = bool(g.get("truncated"))
        if rec is None:
            pr = _partial_truncated(path, d, ctx, n)
            if pr is not None:
                rec, n = pr
                partial = True
        out.setdefault(effort, []).append(
            (ctx, _miss_pct(rec, n), partial))
    if isinstance(ladder, dict):
        efforts = _ladder_efforts(ladder, out)
        for run in ladder.get("runs") or []:
            if not isinstance(run, dict):
                continue
            ctx = _ctx_from_label(run.get("label"))
            if ctx is None:
                continue
            result_json = run.get("result_json") or ""
            no_result = (bool(run.get("instrument"))
                         or run.get("verdict") == "INSTRUMENT"
                         or not result_json
                         or not os.path.exists(result_json))
            if not no_result:
                continue
            for lv in efforts:
                pts = out.setdefault(lv, [])
                if not any(p[0] == ctx for p in pts):
                    pts.append((ctx, 100.0, False))
    for lv in out:
        out[lv].sort(key=lambda x: x[0])
    return out


def collect_corpora(pattern):
    """Return sorted corpus filenames referenced by the result JSONs."""
    out = set()
    for path in sorted(glob.glob(pattern)):
        base = os.path.basename(path)
        if not CTX_RE.search(base) and not GRADE_RE.search(base):
            continue
        try:
            with open(path, encoding="utf-8") as fh:
                d = json.load(fh)
        except Exception:
            continue
        c = d.get("corpus")
        if not c:
            test = d.get("test")
            if test:
                try:
                    import test_needles_v2 as v2
                    meta = v2.NAMED_TESTS.get(test) or {}
                    c = meta.get("subset_corpus") or meta.get("corpus")
                except Exception:
                    pass
        if c:
            out.add(os.path.basename(c))
    return sorted(out)


def collect_speed(pattern):
    """Return {ctx: {"pp", "tg", "effort", "cold"}} from saved arm timings.

    Per context, prefer a cold-prefill arm (cached_tokens <= 2 or < 5% of prompt)
    with the highest uncached prefill rate; if every arm reused a cached prefix,
    fall back to the highest uncached pp reported. pp = pp_tps_uncached (or pp_tps)
    in t/s; tg = tg_tps in t/s. Missing timings are simply absent.
    """
    out = {}
    for path in sorted(glob.glob(pattern)):
        base = os.path.basename(path)
        m = CTX_RE.search(base)
        gm = GRADE_RE.search(base)
        if not m and not gm:
            continue
        mm2 = m or gm
        assert mm2 is not None
        ctx = int(mm2.group(1)[:-1])
        try:
            with open(path, encoding="utf-8") as fh:
                d = json.load(fh)
        except Exception:
            continue
        arms = []
        if isinstance(d.get("arms"), list):
            for a in d["arms"]:
                if isinstance(a, dict) and isinstance(a.get("timing"), dict):
                    arms.append((a.get("effort") or "default", a["timing"]))
        elif isinstance(d.get("arm"), dict) and isinstance(d["arm"].get("timing"), dict):
            eff = (m.group(2) if m else None) or d.get("reasoning_effort") or "default"
            arms.append((eff, d["arm"]["timing"]))
        elif isinstance(d.get("timing"), dict):
            arms.append(((m.group(2) if m else None) or (gm.group(2) if gm else None)
                         or "default", d["timing"]))
        for eff, t in arms:
            pp = t.get("pp_tps_uncached")
            if pp is None:
                pp = t.get("pp_tps")
            tg = t.get("tg_tps")
            if pp is None or tg is None:
                continue
            pt = t.get("prompt_tokens") or 0
            cached = t.get("cached_tokens") or 0
            cold = (cached <= 2) or (pt > 0 and cached / pt < 0.05)
            cand = {"pp": float(pp), "tg": float(tg),
                    "effort": str(eff), "cold": bool(cold)}
            prev = out.get(ctx)
            if prev is None:
                out[ctx] = cand
            elif cand["cold"] and not prev["cold"]:
                out[ctx] = cand
            elif cand["cold"] == prev["cold"] and cand["pp"] > prev["pp"]:
                out[ctx] = cand
    return out


def _order_efforts(series):
    known = [x for x in EFFORT_ORDER if x in series]
    rest = sorted(k for k in series if k not in EFFORT_ORDER)
    return known + rest


def _fmt_pct(p):
    return f"{Decimal(str(p)).quantize(Decimal('0.01'), rounding=ROUND_HALF_UP)}%"


def _font(name, size):
    try:
        return __import__("PIL.ImageFont", fromlist=["ImageFont"]).truetype(
            os.path.join(FONT_DIR, name), size)
    except Exception:
        return __import__("PIL.ImageFont", fromlist=["ImageFont"]).load_default(size)


def _draw_panel(img, offset_x, offset_y, width, height, title, series,
                corpora=None, meta=None):
    from PIL import ImageDraw
    draw = ImageDraw.Draw(img)
    bg = (255, 255, 255)
    fg = (30, 30, 30)
    grid = (225, 225, 225)
    f_title = _font("DejaVuSans-Bold.ttf", 24 if len(title) <= 62 else 20)
    f_axis = _font("DejaVuSans.ttf", 19)
    f_tick = _font("DejaVuSans.ttf", 16)
    f_small = _font("DejaVuSans.ttf", 14)
    f_corpus = _font("DejaVuSans.ttf", 12)
    f_meta = _font("DejaVuSans.ttf", 13)
    ml, mr, mb = 105, 45, 160
    x0 = offset_x + ml
    x1 = offset_x + width - mr

    # Provenance header: engine name/source/release commit; serving GPU,
    # VRAM, driver, CUDA/ROCm/oneAPI version. Missing fields say "not recorded".
    meta_wrapped = []
    for line in meta_lines(meta):
        meta_wrapped.extend(_wrap_text(draw, line, f_meta, x1 - x0))
    draw.text((offset_x + width / 2, offset_y + 24), title,
              font=f_title, fill=fg, anchor="mm")
    meta_y = offset_y + 46
    for k, line in enumerate(meta_wrapped):
        draw.text((x0, meta_y + k * 17), line, font=f_meta, fill=(55, 55, 55))

    mt = 46 + 17 * len(meta_wrapped) + 28
    y_top = offset_y + mt
    y_bot = offset_y + height - mb

    efforts = _order_efforts(series)
    lo = math.log2(8) - 0.18
    hi = math.log2(384) + 0.18

    def xp(ctx):
        return x0 + (math.log2(ctx) - lo) / (hi - lo) * (x1 - x0)

    def yp(pct):
        return y_bot - pct / 105.0 * (y_bot - y_top)

    def _marker(x, y, shape_idx, color, hollow=False):
        r = 7
        box = [x - r, y - r, x + r, y + r]
        if hollow:
            if shape_idx % 4 == 0:
                draw.ellipse(box, outline=color, width=3, fill=bg)
            elif shape_idx % 4 == 1:
                draw.rectangle(box, outline=color, width=3, fill=bg)
            else:
                draw.polygon([(x, y - r), (x + r, y + r), (x - r, y + r)],
                             outline=color, fill=bg)
            return
        if shape_idx % 4 == 0:
            draw.ellipse(box, fill=color, outline=bg, width=1)
        elif shape_idx % 4 == 1:
            draw.rectangle(box, fill=color, outline=bg, width=1)
        else:
            draw.polygon([(x, y - r), (x + r, y + r), (x - r, y + r)],
                         fill=color, outline=bg)

    draw.text((x0, y_top - 25), "Missed needles (%)", font=f_axis, fill=fg)
    draw.text(((x0 + x1) / 2, y_bot + 52),
              "Context length (K tokens, base-2 log scale)", font=f_axis, fill=fg, anchor="mm")

    for pct in (0, 20, 40, 60, 80, 100):
        y = yp(pct)
        draw.line([(x0, y), (x1, y)], fill=grid, width=1)
        draw.text((x0 - 12, y), f"{pct}%", font=f_tick, fill=fg, anchor="rm")
    for ctx in AXIS_CONTEXTS:
        x = xp(ctx)
        draw.line([(x, y_top), (x, y_bot)], fill=grid, width=1)
        draw.text((x, y_bot + 28), f"{ctx}K", font=f_tick, fill=fg, anchor="mm")
    draw.line([(x0, y_top), (x0, y_bot), (x1, y_bot)], fill=fg, width=2)

    if not efforts:
        draw.text((offset_x + width / 2, offset_y + height / 2),
                  "no data", font=f_axis, fill=fg, anchor="mm")
        return

    leg_x = x0 + 14
    leg_y = y_top + 14
    used_rows = 0
    has_unscored = False
    for i, lv in enumerate(efforts):
        color = COLORS.get(lv, (80, 80, 120))
        # Plot only measured points. A run with no scored result is a
        # measured 100% miss point and stays connected; a rung that did not
        # run has no point and no marker.
        pts = series_points(series, lv)
        line_pts = [(xp(ctx), yp(pct)) for ctx, pct, _partial in pts]
        if len(line_pts) > 1:
            draw.line(line_pts, fill=color, width=4)
        for ctx, pct, partial in pts:
            x, y = xp(ctx), yp(pct)
            hollow = partial or pct >= 99.9
            _marker(x, y, i, color, hollow=hollow)
            left_right = 1 if i % 2 == 0 else -1
            tx = x + 10 * left_right
            ty = y - 20 if y > y_top + 34 else y + 10
            text = _fmt_pct(pct) + ("*" if partial else "")
            if hollow:
                has_unscored = True
            draw.text((tx, ty), text, font=f_small, fill=color,
                      anchor="la" if left_right > 0 else "ra")
        # legend entry
        ly = leg_y + used_rows * 27
        draw.line([(leg_x, ly + 9), (leg_x + 34, ly + 9)], fill=color, width=5)
        _marker(leg_x + 17, ly + 9, i, color)
        draw.text((leg_x + 45, ly + 2), lv, font=f_tick, fill=fg)
        used_rows += 1
    # hollow-marker legend key
    if has_unscored:
        ly = leg_y + used_rows * 27 + 5
        draw.ellipse([leg_x + 10, ly, leg_x + 24, ly + 14], outline=(90, 90, 90),
                     width=3, fill=bg)
        draw.text((leg_x + 45, ly - 3),
                  "RUN, NO RESULT = 100% miss (hollow) · * partial",
                  font=f_tick, fill=fg)

    # corpus filenames at the bottom of each panel
    if corpora:
        text = "Corpus: " + ", ".join(corpora)
        lines = []
        cur = ""
        for word in text.split(" "):
            cand = (cur + " " + word).strip()
            if cur and draw.textlength(cand, font=f_corpus) > (x1 - x0):
                lines.append(cur)
                cur = word
            else:
                cur = cand
        if cur:
            lines.append(cur)
        cy = y_bot + 82
        for line in lines:
            draw.text((x0, cy), line, font=f_corpus, fill=(80, 80, 80))
            cy += 17


def render_png(datasets, out_path, meta=None, cols=None):
    from PIL import Image
    panels = len(datasets)
    pw, ph = 1200, 920
    cols = cols or panels
    cols = max(1, min(cols, panels))
    rows = (panels + cols - 1) // cols
    footer_lines = []
    for item in datasets:
        speeds = item[4] if len(item) > 4 else None
        if not speeds:
            continue
        pieces = [f"{ctx}K {speeds[ctx]['pp']:,.0f}/{speeds[ctx]['tg']:.1f}"
                  for ctx in AXIS_CONTEXTS if ctx in speeds]
        if pieces:
            prefix = ""
            if len(datasets) > 1:
                lbl = str(item[0]).split(" — ")[0]
                if len(lbl) > 44:
                    lbl = lbl[:43] + "…"
                prefix = lbl + ": "
            footer_lines.append(prefix + "Speed pp/tg (t/s, cold-prefill arm at each rung): "
                                + " · ".join(pieces))
    f_speed = _font("DejaVuSans.ttf", 14)
    wrapped = []
    for text in footer_lines:
        cur = ""
        for word in text.split(" "):
            cand = (cur + " " + word).strip()
            if cur and f_speed.getlength(cand) > pw * cols - 40:
                wrapped.append(cur)
                cur = word
            else:
                cur = cand
        if cur:
            wrapped.append(cur)
    body_h = ph * rows
    img = Image.new("RGB", (pw * cols, body_h + 55 + len(wrapped) * 19), (255, 255, 255))
    for i, item in enumerate(datasets):
        title, series = item[0], item[1]
        corpora = item[2] if len(item) > 2 else []
        panel_meta = item[3] if len(item) > 3 else meta
        col_i, row_i = i % cols, i // cols
        _draw_panel(img, col_i * pw, row_i * ph, pw, ph, title, series, corpora, panel_meta)
    draw = __import__("PIL.ImageDraw", fromlist=["ImageDraw"]).Draw(img)
    f_note = _font("DejaVuSans.ttf", 15)
    draw.text((20, body_h + 18), PLOT_NOTE,
              font=f_note, fill=(70, 70, 70))
    cy = body_h + 38
    for line in wrapped:
        draw.text((20, cy), line, font=f_speed, fill=(70, 70, 70))
        cy += 19
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    img.save(out_path)


def _load_results_meta(results_dir):
    """Optional results_dir/meta.json provenance file (engine/host fields)."""
    p = os.path.join(results_dir, "meta.json")
    if os.path.exists(p):
        try:
            with open(p, encoding="utf-8") as fh:
                d = json.load(fh)
            return d if isinstance(d, dict) else {}
        except Exception:
            return {}
    return None


def plot_results_dir(results_dir, out_path, title, meta=None):
    """Collect result JSONs in a completed run directory and write one PNG.

    meta: provenance dict (engine_name/engine_source/engine_commit/gpu_type/
    gpu_vram/driver/cuda/rocm/oneapi). If None, results_dir/meta.json is read
    when present; otherwise every field renders as 'not recorded'.
    """
    pattern = os.path.join(results_dir, "*.json")
    series = collect_series(pattern)
    corpora = collect_corpora(pattern)
    speeds = collect_speed(pattern)
    if meta is None:
        meta = _load_results_meta(results_dir) or {}
    render_png([(title, series, corpora, meta, speeds)], out_path)
    return out_path


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--series", action="append", required=True,
                    help="TITLE::GLOB (repeatable; one panel per --series)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--meta-json", default=None,
                    help="JSON file with engine/host provenance fields")
    ap.add_argument("--engine-name", default=None)
    ap.add_argument("--engine-source", default=None)
    ap.add_argument("--engine-commit", default=None)
    ap.add_argument("--gpu-type", default=None)
    ap.add_argument("--vram", "--gpu-vram", dest="gpu_vram", default=None)
    ap.add_argument("--driver", default=None)
    ap.add_argument("--cuda", default=None)
    ap.add_argument("--rocm", default=None)
    ap.add_argument("--oneapi", default=None)
    args = ap.parse_args()
    meta = {}
    if args.meta_json:
        try:
            with open(args.meta_json, encoding="utf-8") as fh:
                d = json.load(fh)
            if isinstance(d, dict):
                meta.update(d)
        except Exception as e:
            raise SystemExit(f"FATAL: cannot read --meta-json {args.meta_json}: {e}")
    for k in META_FIELDS:
        v = getattr(args, k if k != "gpu_vram" else "gpu_vram", None)
        if v is not None:
            meta[k] = v
    datasets = []
    for spec in args.series:
        if "::" not in spec:
            raise SystemExit(f"FATAL: --series must be TITLE::GLOB, got {spec!r}")
        title, pattern = spec.split("::", 1)
        datasets.append((title, collect_series(pattern), collect_corpora(pattern),
                         meta, collect_speed(pattern)))
    render_png(datasets, args.out, meta=meta)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
