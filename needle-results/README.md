# needle-results/

Tracked, durable copies of needle-test results run with this suite. `results/` stays scratch/gitignored; a finished
needle run is copied here so the numbers, grades and plots live in the repo.

## Layout

`needle-results/<YYYY-MM-DD>-<model>-<ctx>/`
- `needles-v2-*.json` — summary JSON from `test_needles_v2.py` (one file per test: common-word, quick-8k/16k/32k, effort sweeps, deep runs).
- `*.grade.json`, `*.answer.txt` — per-arm grade and extracted answer.
- `*.png` — plots from the suite's own tools (see below).
- `summary.md` — run provenance (date, served id, base URL, suite HEAD), arm table, verdict and notes.
- Raw response text (`*.raw.json`, `*.reasoning.txt`) is deliberately NOT committed — it is large and re-derivable from the run dir.

## Plot commands (suite's own tools, no hand-rolled charts)

```
python3 run_needle_length_ladder.py --base-url <url>/v1 --model <id> --api-key none \
  --ctx <ctx> --out-dir <results>/ladder --plot-title "<label>"
#   full 8K..384K context ladder -> <results>/ladder/missrate.png (+ ladder.json, per-rung JSON/logs)

~/.local/bin/python plot_missrate_context.py --series "<label> <glob>" \
  --engine-name "…" --gpu-type "…" --vram "…" --driver "…" --cuda "…" --out missrate.png
#   8K..384K miss-rate vs context curves with provenance footer (manual re-plot)
```

## Rules

- Runs are engine-direct (`--base-url http://<host>:8000/v1`, bare served name, keyless); never through Bifrost.
- Run each suite test ONCE with suite defaults — never add `--repeats` / `--vary-prompt` (owner directive 2026-12-30).
- Record the suite commit hash that produced the run in `summary.md`.
- Never edit a stored JSON to change a result; append a dated note in `summary.md` instead.
- Empty-content/truncated arms are INCONCLUSIVE, never scored as recall.
