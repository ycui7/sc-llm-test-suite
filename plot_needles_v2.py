#!/usr/bin/env python3
"""Render needles-v2 summary JSON(s) to a PNG report.
Usage: plot_needles_v2.py <results-dir> <out-prefix>
Reads <dir>/needles-v2-common.json and <dir>/needles-v2-codeword.json if present.
Run with env -u PYTHONPATH /home/ycui/benchy-venv/bin/python
"""
import json, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def load(d, name):
    p = os.path.join(d, f"needles-v2-{name}.json")
    return (json.load(open(p)), p) if os.path.exists(p) else (None, p)

def num(x, fmt="{:.3f}"):
    return "n/a" if x is None else fmt.format(x)

def panel_recall(ax, arms, n, title):
    rec = [a["grade"]["strict_recall"] if a.get("grade") else 0 for a in arms]
    labels = [f"arm {a['arm']}" for a in arms]
    bars = ax.bar(labels, [r / max(n, 1) for r in rec], color=["#2b8a3e", "#2b8a3e", "#2b8a3e"])
    for b, r in zip(bars, rec):
        ax.text(b.get_x() + b.get_width()/2, min(r / max(n, 1), 1.0) + 0.005,
                f"{r}/{n}", ha="center", fontsize=9)
    ax.set_ylim(0, 1.05); ax.set_ylabel("recall (content-only)")
    ax.set_title(title)
    ax.axhline(0.99, color="#e03131", lw=0.8, ls="--")

def panel_deciles(ax, g, title):
    rows = g.get("position_deciles") or []
    if not rows:
        ax.axis("off"); return
    xs = [r["decile"] for r in rows]
    ys = [r["miss_rate"] if r["miss_rate"] is not None else 0 for r in rows]
    ax.bar([str(x) for x in xs], ys, color="#5f3dc4")
    ax.set_xlabel("haystack position decile"); ax.set_ylabel("miss rate")
    ax.set_title(title)

def panel_bins(ax, g, title):
    rows = g.get("token_length_bins") or []
    if not rows:
        ax.text(0.5, 0.5, "no token-length bins (common set)", ha="center", va="center",
                transform=ax.transAxes); ax.set_title(title); return
    xs = [f"{r['lo']}–{r['hi']}" for r in rows]
    ys = [r["miss_rate"] if r["miss_rate"] is not None else 0 for r in rows]
    ax.bar(xs, ys, color="#1971c2")
    for i, r in enumerate(rows):
        if r["missed"]:
            ax.text(i, ys[i], f"{r['missed']}/{r['expected']}", ha="center",
                    va="bottom", fontsize=7)
    ax.set_xlabel("codeword token length"); ax.set_ylabel("miss rate")
    ax.set_title(title)

def panel_speed(ax, arms, title):
    labels = [f"arm {a['arm']}" for a in arms]
    pp = [(a.get("timing") or {}).get("pp_tps") or 0 for a in arms]
    tg = [(a.get("timing") or {}).get("tg_tps") or 0 for a in arms]
    x = range(len(arms)); w = 0.38
    ax.bar([i - w/2 for i in x], pp, w, color="#f08c00", label="prefill t/s")
    ax2 = ax.twinx()
    ax2.bar([i + w/2 for i in x], tg, w, color="#c92a2a", label="decode t/s")
    ax.set_xticks(list(x)); ax.set_xticklabels(labels)
    ax.set_ylabel("pp t/s", color="#f08c00"); ax2.set_ylabel("tg t/s", color="#c92a2a")
    ax.set_title(title)

def render(d, outpng):
    figs = []
    for name in ("common", "codeword"):
        summ, path = load(d, name)
        if not summ:
            continue
        arms = summ.get("arms") or ([summ["arm"]] if summ.get("arm") else [])
        if not arms:
            continue
        n = max((sum(r["expected"] for r in ((a.get("grade") or {}).get("position_deciles") or [])) or 0)
                for a in arms) or 2048
        ok = summ.get("ok")
        fig, axs = plt.subplots(2, 2, figsize=(12, 8))
        fig.suptitle(f"needles-v2: {summ.get('test')}  —  {summ.get('model')}  "
                     f"({'PASS' if ok else 'FAIL'})   ctx 1,048,576 · T=1.0 · thinking on",
                     fontsize=12)
        panel_recall(axs[0][0], arms, n, "recall per timed arm")
        panel_bins(axs[0][1], arms[0].get("grade") or {}, "miss rate by token length (arm 0)")
        panel_deciles(axs[1][0], arms[0].get("grade") or {}, "miss rate by position decile (arm 0)")
        sp = summ.get("jobs", {}).get("speed") or {}
        ppm = (summ.get("pp_tps_stats") or sp.get("pp_tps") or {}).get("mean")
        tgm = (summ.get("tg_tps_stats") or sp.get("tg_tps") or {}).get("mean")
        panel_speed(axs[1][1], arms, f"speed: pp/tg per arm (mean pp={num(ppm,'{:.0f}')}, tg={num(tgm,'{:.1f}')})")
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        p = outpng + f"-{name}.png"
        fig.savefig(p, dpi=130)
        plt.close(fig)
        figs.append(p)
        print("wrote", p)
    return figs

if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    out = render(sys.argv[1], sys.argv[2])
    print("VERDICT: rendered", len(out), "panel figure(s)")
