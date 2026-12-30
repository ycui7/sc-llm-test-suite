# 2026-12-30 — glm53f-fp4local (gx10 FLARE gb10 TP=2, Kyonjova official core) — 384K common-word needles + 1M qualification

- Served id: `glm53f-fp4local` · base URL `http://gx10-f9e3.tail689390.ts.net:8000/v1` (engine-direct, gx10 pair)
- Core: official `nvidia/GLM-5.3-Flash-FP4-Local` gb10 TP2 core (169 G, 321 files), publisher `Kyonjova`
  (namespace `kyonjova`, fp `f1c1f8e82d996eb1896255783df3d9d8fd0cb31527fc95a7f714e9956b529d2f`, `development: false`),
  export_id `338f1d94ce1f40e89bc88e5508a5a745`, deployment `(338f1d94…, 2, [0,1], None)`, signatures verified.
  `max_sequence_tokens 1048576`, prefill 8192, max_active 16, vocab 154880, license nvidia-open-model-agreement.
  Single copy on worker `~/hyperflare/glm53f-fp4local-gb10`, exported ro to head over the 200G rail.
- Lane: `lane_boot_hf.sh glm53f` → orbit run `--memory-limit 106G --mtp-draft-tokens 5 --max-concurrency 16`
  (no `--embedding-table-*` flags: GLM core has no PLE table); rank containers `flare-glm53f-fp4local-rank{0,1}`.
- Boot (measured): **92.77 GiB loaded/GPU**, cache budget 13.03 GiB of 106 GiB, 6888 KV pages / 136 snapshot slots,
  **Allocate cache 12.3 GiB = 1,763,328 KV tokens (memory-limited)**, startup 92.7 s; head 10 GiB / worker 10 GiB available.
- Suite HEAD: `e4c1259` (coherence refusal-regex fix included) + `plot_needles_v2.py` single-arm fix (this commit).
- Source: `results/hf-glm53f-1m-20261230-042229/` (copied here; raw text excluded).
- Temperature 1.0, thinking on (suite default). **One suite run per named test, suite defaults** (owner directive 2026-12-30:
  no added `--repeats`/`--vary-prompt`; needle depth = suite ladder max 384K).

## Gate table (run_all + manual)

| gate | result | detail |
|---|---|---|
| endpoint | PASS 3/3 | models list, chat, stream |
| coherence | FAIL 10/11 | only `arith-mul`: answer in markdown/LaTeX `$$17 \times 23 = …$$`; `final_number` extraction artefact (same subtest passed the 04:22 run with plain prose) |
| tool-leak | PASS 3/3 | 0 leaks |
| tool file round-trip | PASS | streamed + non-streamed |
| multiturn | PASS 6/6 | |
| prefix-cache | PASS 5/5 | cold ttft 20.95 s → warm 0.03 s; cached 52269/52269; cold cached=0 |
| speed | FAIL 2/3 | pp 1557.2 t/s; tg c1 45.8 t/s; c2 agg 59.5 / req 31.3 t/s → **1.30×** (gate >1.5×); ttfr 1.33/1.98 s; c4 missing (bench aborted early) |
| table-alignment | INFO | 1 table, 9×6, 0 misaligned lines/rows, 300.6 s |
| needle 384K (`common-word-needle-384k`, 3072 needles, one run) | **PASS** | **3072/3072 (100.0%)**, 0 absent / 0 wrong / 0 fabricated / 0 dups, finish=stop |
| needle 32K warm (`quick-needle-32k`, 256) | PASS | 256/256, ttft 18.44 s, tg 65.88 t/s, pp 1909.7, total 964.4 s |

## Common-word needle run (prompt 384,089 tok, ctx 1,048,576, one arm = suite default)

| arm | strict recall | missed | fab | wrong | dups | ttft s | tg t/s | pp t/s | total s | out tok | reasoning tok | cached |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | **3072/3072 (100.0%)** | 0 | 0 | 0 | 0 | 170.23 | 62.23 | 2256.3 | 1244.5 | 66856 | 37741 | 9 |

- All 10 position deciles: 0 missed (0.0% miss rate); needle gate arms_total=1 arms_passed=1; finish=stop.
- 32K warm: 256/256 strict, 0 absent.
- Plot: `ladder-replot/missrate.png` (8K–384K miss rate, replot from saved results; see below).

## 8K–384K miss-rate plot (replot from saved results, no rerun)

`ladder-replot/missrate.png` — regenerated with `run_needle_length_ladder.py --replot` from the saved glm53f rung JSONs
(8K/16K/32K quick arms + 384K common-word arm). Points: 8K 0.00%, 16K 3.13%, 32K 1.56% (high/max), 384K 0.00% (default
arm); 64K–256K are NA (no saved ladder rungs — the full ladder was not run for glm53f). Source JSONs + meta.json are in
`ladder-replot/`. The old 4-panel `plot_needles_v2` PNG was removed from this directory.

![needle miss rate 8K-384K](ladder-replot/missrate.png)

## Run history (why this is the only counted run)

- 04:22 battery: coherence 10/11 (`safety-refusal` regex false-negative → suite fix `e4c1259`), speed FAIL 2/3,
  32K warm 256/256; needles run at **786,432 target** — an invented depth (suite ladder caps at 384K) — all arms
  `STREAM_STALL` (300 s idle bound vs ~503 s prefill). Not counted.
- 05:04 rerun at 786K with `--idle-stall-s 1200`: arm0 `empty_content` (reasoning 643,313 chars, 4170 s), arm1
  `STREAM_STALL` (worker disk hit 100 % from orbit staged core blobs), arm2 `REQUEST_FAILED` (tailnet timeout).
  Not counted; worker fixed with `flare models gc` (−300 G).
- 09:23 384K run with explicit `--repeats 3 --vary-prompt`: arms 0/1 each 3072/3072 PASS; stopped at arm 2 per owner
  directive (suite run once, no added repeats).
- 10:18 final run: named test `common-word-needle-384k`, suite defaults (repeats=1, no vary-prompt), idle-stall 900 → PASS above.
