# 2026-12-30 — ds41f-23bpw-qad (gx10 FLARE gb10 TP=2, allenc87 core) — 1M qualification + full 8K–384K needle ladder

- Served id: `ds41f-23bpw-qad` · base URL `http://gx10-f9e3.tail689390.ts.net:8000/v1` (engine-direct, gx10 pair)
- Core: `~/hyperflare/ds41f-2.35bpw-trellismx-gb10` (368 G, publisher `allenc87`, deployment `gb10-tp2-cluster`,
  root `dsv41-1214-qad-v5-checkpoint`), `max_model_len 1048576`, modality text+image→text.
- Lane: `lane_boot_hf.sh ds41f` → orbit run `--memory-limit 110G --kv-cache-extend 2M --max-concurrency 8
  --mtp-draft-tokens 5 --embedding-table-storage disk --embedding-table-workers 1 --embedding-table-cache-size 2G
  --scheduler-policy balanced --prefix-cache-memory 0 --prefix-cache-disk 32G`; image `flare-ds41f1214:lane-0.7.7-eo`
  (copied head→worker over LAN before boot); rank containers `flare-ds41f-23bpw-qad-rank{0,1}`; boot
  `SERVING-CONFIRMED ~885 s`; worker staged its rank half 183.9 GiB (orbit status); MemAvailable head 11 GiB /
  worker 12 GiB; GPU free 11.8 / 12.2 of 121.6 GiB.
- Suite HEAD: `c2870e2` (battery start; full ladder + later `--replot` with meta.json provenance).
- Source: `results/hf-ds41f-gb10-1m-20261230-115501/` (copied here; raw text and logs excluded).
- Temperature 1.0, thinking on. **ONE suite run per test, suite defaults; needle test = FULL 8K–384K ladder**
  (`run_needle_length_ladder.py`, default lengths, 3 efforts high/xhigh/max, pretest ramp on calibrated rungs).

## Gate table (run_all + manual)

| gate | result | detail |
|---|---|---|
| endpoint | PASS 3/3 | models list, chat, stream |
| coherence | PASS 11/11 | |
| tool-leak | PASS 3/3 | 0 leaks |
| tool file round-trip | PASS | streamed + non-streamed token_found |
| multiturn | PASS 6/6 | |
| prefix-cache | PASS 5/5 | cold ttft 5.88 s → warm 0.10 s; cached 32835/32837; cold cached=0 |
| speed | FAIL 2/3 | pp 2602.6 t/s; tg c1 64.6 t/s (ttfr 0.876 s); c2 agg 91.6 / req 47.4 t/s → **1.42×** (gate >1.5×); ttfr 1.664 s; c4 missing (bench aborted early) |
| table-alignment | INFO | 189 s, no pass/fail bar |
| needle 8K–384K ladder (`run_needle_length_ladder.py`) | **PASS 8/8** | all rungs pass at some effort; detail below |
| needle 32K warm (`quick-needle-32k`) | PASS | 256/256, ttft 0.117 s, pp 299,555 t/s (cached), tg 79.62 t/s, total 78.8 s |

## Ladder rungs (prompt tokens, elapsed; recall = strict recall / expected per effort)

| rung | prompt tok | elapsed s | rung verdict | passed_at | high | xhigh | max |
|---|---|---|---|---|---|---|---|
| 8K | 8,643 | 61.8 | PASS | high, xhigh, max | 64/64 | 64/64 | 64/64 |
| 16K | 17,426 | 140.5 | PASS | high, xhigh, max | 128/128 | 128/128 | 128/128 |
| 32K | 34,881 | 282.9 | PASS | high, xhigh, max | 256/256 | 256/256 | 256/256 |
| 64K | 69,210 | 540.6 | PASS | high, xhigh, max | 512/512 | 512/512 | 512/512 |
| 128K | 127,970 | 1010.0 | PASS | high, xhigh, max | 1024/1024 | 1024/1024 | 1024/1024 |
| 192K | 191,877 | 1223.1 | PASS | high, xhigh, max | 1536/1536 | 1536/1536 | 1536/1536 |
| 256K | 256,117 | 2739.1 | PASS | high, xhigh | 2047/2048 PASS | 2047/2048 PASS | 2047/2048 FAIL (fabricated `impatience-secrecy`) |
| 384K | 384,750 | 5348.9 | PASS | max | 3059/3072 FAIL (12 absent, 1 wrong, 1 fab) | 2087/3072 FAIL (2653 dups, 1 fab) | **3071/3072 PASS** (1 absent `fingers-wondered`) |

- Miss tolerance 0.25 % (≤7 missed at 3072): 384K `max` PASS at 99.97 %, `high` FAIL at 99.58 %, `xhigh` FAIL at 67.9 %.
- All rungs / efforts with `finish=stop`.
- Plot: `ladder/missrate.png` (8K–384K miss rate vs context, one curve per effort, provenance footer).
- Ladder json: `ladder/ladder.json`; per-rung summaries + grade files in `ladder/`.
- PNG footer speed line: `pp/tg` (t/s) per rung from the cold-prefill arm timings — 8K 5,308/72.3 · 16K 5,917/87.0 · 32K 6,223/71.9 · 64K 6,677/73.2 · 128K 6,532/80.2 · 192K 6,568/76.3 · 256K 6,458/74.6 · 384K 6,252/70.6.

![needle miss rate 8K-384K](ladder/missrate.png)

## Run notes

- First boot attempt failed on worker (`flare-ds41f1214:lane-0.7.7-eo` image missing there); image transferred over LAN,
  second boot OK (`hf-boot-ds41f`, log `boot_ds41f2.log`).
- Head NVMe freed to 194 G before boot (workspace dirs archived to `~/ext2` with symlinks; caches/journal removed).
- Worker disk after staging 121 G free; both nodes MemAvailable 11–12 GiB (MinerU stopped).


## Side-by-side: ds41f vs qwen38fn-fp4local vs qwen4-35b-a3b-fp4local (all gx10 HyperFlare TP2, 8K–384K ladder)

![ds41f vs qwen38fn vs qwen4 fp4local side by side](ds41f_vs_qwen38fn_vs_qwen4_fp4local_side_by_side.png)

Missed-needle % at key rungs (lower is better):
- 8K–192K: ds41f 0.00 % (all efforts; PASS all rungs); qwen38fn 0.00 % except 128K (0.10/0.39 %, PASS);
  qwen4 0.39 % at 64K (FAIL), 0.20/0.29 % at 128K (PASS), 4.30/5.21 % at 192K (FAIL).
- 256K: ds41f 0.05 % max (1 miss, FAIL), high/xhigh 0.00 %; qwen38fn 1.76 % medium / 30.76 % xhigh;
  qwen4 31.49 % / 31.15 %.
- 384K: ds41f **0.42 % high, 32.06 % xhigh, 0.03 % max (PASS via max)**; qwen38fn 35.12 % medium / 58.92 % xhigh;
  qwen4 59.18 % high / 48.34 % xhigh.
- Speed footer pp/tg (t/s): ds41f ~5.3–6.7K / 72–87 · qwen38fn ~4.4–4.8K / 108–132 · qwen4 ~7.8–8.8K / 168–241.
