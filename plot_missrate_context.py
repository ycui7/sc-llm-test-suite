#!/usr/bin/env python3
"""Plot needle miss rate vs context length, one curve per reasoning effort.

Inputs are needle result JSONs from the suite (single-arm `*.json` with an
`arm` grade block, or effort-sweep JSONs with a `levels` block). X axis is a
base-2 log scale over context length. Empty-content arms (no scored answer)
are plotted at 100% missed and flagged in the footer.

Usage:
  python3 plot_missrate_context.py \
    --series "Qwen3.8-27B TP2 MTP=/path/qwen38-*.json" \
    --series "Qwen4-35B-A3B RadixArk TP2=/path/qwen4-*.json" \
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


def collect_series(pattern):
    """Return {effort: [(context_k, miss_pct, partial), ...]} sorted by context."""
    out = {}
    for path in sorted(glob.glob(pattern)):
        base = os.path.basename(path)
        m = CTX_RE.search(base)
        if not m:
            continue
        ctx = int(m.group(1)[:-1])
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
            continue
        effort = m.group(2) or d.get("reasoning_effort") or "default"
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
    for lv in out:
        out[lv].sort(key=lambda x: x[0])
    return out


def collect_corpora(pattern):
    """Return sorted corpus filenames referenced by the result JSONs."""
    out = set()
    for path in sorted(glob.glob(pattern)):
        if not CTX_RE.search(os.path.basename(path)):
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


def _draw_panel(img, offset_x, offset_y, width, height, title, series, corpora=None):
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
    ml, mr, mt, mb = 105, 45, 95, 160
    x0 = offset_x + ml
    x1 = offset_x + width - mr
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

    draw.text((offset_x + width / 2, offset_y + 45), title,
              font=f_title, fill=fg, anchor="mm")
    draw.text((x0, offset_y + 64), "Missed needles (%)", font=f_axis, fill=fg)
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
    has_na = False
    for i, lv in enumerate(efforts):
        color = COLORS.get(lv, (80, 80, 120))
        real = {p[0]: p for p in series.get(lv, [])}
        real_pts = [real[c] for c in AXIS_CONTEXTS if c in real]
        if len(real_pts) > 1:
            draw.line([(xp(p[0]), yp(p[1])) for p in real_pts],
                      fill=color, width=4)
        for ctx in AXIS_CONTEXTS:
            p = real.get(ctx)
            if p is None:
                has_na = True
                is_na = True
                pct = 100.0
                partial = False
            else:
                is_na = False
                pct = p[1]
                partial = bool(p[2]) if len(p) > 2 else False
            x, y = xp(ctx), yp(pct)
            hollow = is_na or partial or pct >= 99.9
            marker_color = (140, 140, 140) if is_na else color
            _marker(x, y, i, marker_color, hollow=hollow)
            left_right = 1 if i % 2 == 0 else -1
            tx = x + 10 * left_right
            ty = y - 20 if y > y_top + 34 else y + 10
            if is_na:
                text = "NA"
            else:
                text = _fmt_pct(pct) + ("*" if partial else "")
                if hollow:
                    has_unscored = True
            draw.text((tx, ty), text, font=f_small, fill=marker_color,
                      anchor="la" if left_right > 0 else "ra")
        # legend entry
        ly = leg_y + used_rows * 27
        draw.line([(leg_x, ly + 9), (leg_x + 34, ly + 9)], fill=color, width=5)
        _marker(leg_x + 17, ly + 9, i, color)
        draw.text((leg_x + 45, ly + 2), lv, font=f_tick, fill=fg)
        used_rows += 1
    # hollow-marker legend keys
    if has_unscored:
        ly = leg_y + used_rows * 27 + 5
        draw.ellipse([leg_x + 10, ly, leg_x + 24, ly + 14], outline=(90, 90, 90),
                     width=3, fill=bg)
        draw.text((leg_x + 45, ly - 3), "UNSCORED / PARTIAL (100% or *)",
                  font=f_tick, fill=fg)
        used_rows += 1
    if has_na:
        ly = leg_y + used_rows * 27 + 5
        draw.ellipse([leg_x + 10, ly, leg_x + 24, ly + 14], outline=(140, 140, 140),
                     width=3, fill=bg)
        draw.text((leg_x + 45, ly - 3), "NA (no result, at 100%)",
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


def render_png(datasets, out_path):
    from PIL import Image
    panels = len(datasets)
    pw, ph = 1200, 920
    img = Image.new("RGB", (pw * panels, ph + 55), (255, 255, 255))
    for i, item in enumerate(datasets):
        title, series = item[0], item[1]
        corpora = item[2] if len(item) > 2 else []
        _draw_panel(img, i * pw, 0, pw, ph, title, series, corpora)
    draw = __import__("PIL.ImageDraw", fromlist=["ImageDraw"]).Draw(img)
    f_note = _font("DejaVuSans.ttf", 15)
    draw.text((20, ph + 18),
              "Miss rate = missed/expected. Unscored: hollow, EMPTY_CONTENT at 100% "
              "or truncated partial (*). NA = no result at 100%. X-axis fixed 8K-384K.",
              font=f_note, fill=(70, 70, 70))
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    img.save(out_path)


def plot_results_dir(results_dir, out_path, title):
    """Collect result JSONs in a completed run directory and write one PNG."""
    pattern = os.path.join(results_dir, "*.json")
    series = collect_series(pattern)
    corpora = collect_corpora(pattern)
    render_png([(title, series, corpora)], out_path)
    return out_path


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--series", action="append", required=True,
                    help="TITLE::GLOB (repeatable; one panel per --series)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    datasets = []
    for spec in args.series:
        if "::" not in spec:
            raise SystemExit(f"FATAL: --series must be TITLE::GLOB, got {spec!r}")
        title, pattern = spec.split("::", 1)
        datasets.append((title, collect_series(pattern), collect_corpora(pattern)))
    render_png(datasets, args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
