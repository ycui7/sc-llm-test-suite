# 2026-12-30 — glm53f-fp4local (gx10) — quick needle rungs 8K / 16K / 32K

- Served id: `glm53f-fp4local` · base URL `http://gx10-f9e3.tail689390.ts.net:8000/v1` (engine-direct, gx10 pair;
  the lane was the vLLM `vllm-glm53f-fp4local-500k-mtp5` run, NOT a FLARE lane — do not treat as FLARE qualification)
- Tests: `quick-needle-32k` (256 needles, effort sweep high/max), `quick-needle-16k` (128, high), `quick-needle-8k` (64, high/max)
- Source: `results/glm53f-fp4local-quick32-eff-20261230/`, `results/glm53f-fp4local-arms-20261230/`
- Suite HEAD at add time: `3aafb67`

| rung | effort | recall | verdict |
|---|---|---|---:|---|
| 8K | high | 64/64 | PASS |
| 8K | max | 64/64 | PASS |
| 16K | high | 124/128 | FAIL |
| 32K | high | 252/256 | FAIL |
| 32K | max | 252/256 | FAIL |

Logs: `quick32.log`, `arms-battery.log`; answers/grades per arm in this dir.
Plots: `missrate.png` (from `plot_missrate_context.py` during the run).
Note: 32K prompt was ~35,216 tokens; pp ~2.14–2.18K tok/s, tg ~59.7–60.1 tok/s.
