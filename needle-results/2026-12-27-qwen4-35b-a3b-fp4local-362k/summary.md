# 2026-12-27 — qwen4-35b-a3b-fp4local (gx10) — 362K common-word needles + effort/deep sweeps

- Served id: `qwen4-35b-a3b-fp4local` · base URL `http://gx10-f9e3.tail689390.ts.net:8000/v1` (engine-direct, gx10)
- Tests: `needles-v2-common` (2048 needles) + `needles-effort-{off,low,high,xhigh}` + `needles-deep-920k`
- Prompt ~371K tokens (common), T=1.0, thinking on
- Source: `results/qwen4-fp4local-direct-20261227-184133/` (copied here; raw text excluded)
- Suite HEAD at add time: `3aafb67`

| file | arm recalls (/2048) | ok |
|---|---|---|
| needles-v2-common.json | 1017, 1446, 1501 | false |
| needles-effort-off.json | 1102, 1561, 1315 | false |
| needles-effort-low.json | 976, 1328, 1176 | false |
| needles-effort-high.json | 1330, 1107, 782 | false |
| needles-effort-xhigh.json | (grades present) | false |
| needles-deep-920k.json | 91, 625 | false |

Notes: all arms show absent needles and some fabricated codewords (e.g. `affection-lately`, `water-*`-style made-up
pairs) — see `*.grade.json` and `*.answer.txt`. Common-word recall is far below the 2048/2048 bar at ~371K.
Plot: `needles-v2-common.png`.
