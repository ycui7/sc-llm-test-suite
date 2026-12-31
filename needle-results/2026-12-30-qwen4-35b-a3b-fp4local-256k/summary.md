# 2026-12-30 — qwen4-35b-a3b-fp4local (gx10 FLARE gb10 TP=2) — full 8K–384K ladder (1M ctx) + 256K-era gates

- Served id: `qwen4-35b-a3b-fp4local` · base URL `http://gx10-f9e3.tail689390.ts.net:8000/v1` (engine-direct, gx10 pair)
- Core: nvidia/Qwen4-35B-A3B-FP4-Local `gb10`, deployment `gb10-tp2-cluster` (ctx 1,048,576 native), single copy on head
  `~/hyperflare/qwen4-35b-a3b-fp4local-gb10` (56 manifest files, 60,677,138,436 B + publisher.json), all 4 deployments kept on disk
  (FLARE stats every manifest payload). Signature verify: 4 signatures OK (publisher nvidia, fp 52e4c188…).
- Lane: `flare orbit run … --memory-limit 44G --kv-cache-limit 1048576 --max-concurrency 8 --mtp-draft-tokens 7`,
  containers `flare-qwen4-35b-a3b-fp4local-rank{0,1}` (host net, `/dev/infiniband`).
- Boot (measured): load 15.53 GiB/GPU (rank0) + 15.81 GiB (rank1); Plan cache budget 26.30/26.02 GiB;
  **Allocate cache 5.9 GiB = 1,048,576 KV tokens** (5.9 KiB/token, "limited by token limit"); startup 13.7 s / 12.3 s;
  MemAvailable after boot ≈ 91 GiB of 121.6.
- Ops target: the old 256K / 3-4 needle rule is RETIRED. Lane serves `max_model_len 1,048,576` (native; KV pool 1M tokens);
  the ladder ran with --ctx 1048576 over all 8 rungs 8K–384K (2026-12-30 16:53–18:02 PT, suite HEAD `bb74623` + `--replot`).
- Suite HEAD: `3292fbab` (sc-llm-test-suite, pulled before run)
- Source: `results/hf-qwen4-256k-20261230-010506/` (copied here; raw text excluded)
- Temperature 1.0, thinking on (suite default).

## Gate table (run_all + manual)

| gate | result | detail |
|---|---|---|
| endpoint | PASS | models list, chat, stream |
| coherence | FAIL 10/11 | `arith-add` grader heuristic: model answered 1,111,111,110 (correct); `final_number()` picked a later integer from the trailing explanation |
| tool-leak | PASS 3/3 | 0 leaks |
| tool file round-trip | PASS | streamed + non-streamed, `token_found` |
| multiturn | PASS | |
| prefix-cache | PASS 5/5 | cold ttft 8.97 s → warm 0.04 s; cached 81045/81045; cold cached=0 |
| speed | FAIL 2/3 | pp ~5.25K tok/s; tg c1 172.0 t/s, c2 agg 223.7 t/s (1.30×, gate needs >1.5×), c2 req 123.4; c4 missing (bench aborted early) |
| table-alignment | INFO | |
| needle full 8K–384K ladder (`run_needle_length_ladder.py`) | **FAIL 4/8** | 8K/16K/32K/128K PASS; 64K FAIL 510/512; 192K FAIL 1470/1536 (high), 1456/1536 (xhigh); 256K FAIL 1403/2048, 1410/2048; 384K FAIL 1254/3072 (high), 1587/3072 (xhigh) |
| needle 32K warm rerun (256) | PASS | 256/256, ttft 4.11 s, tg 174.4 t/s |

## Full 8K–384K ladder (2026-12-30 16:53–18:02 PT)

- Command: `scripts/needle_ladder_only.sh qwen4-35b-a3b-fp4local 1048576 all "<title>"` → suite
  `run_needle_length_ladder.py` (suite HEAD `bb74623`; PNG replotted with speed footer).
- Efforts auto-discovered from FLARE: `xhigh`, `high` (low/off below suite floor).
- Result: **FAIL 4/8 rungs PASS** (failed 64K, 192K, 256K, 384K; miss tolerance 0.25 %).

| rung | prompt tok | elapsed s | rung verdict | high | xhigh |
|---|---|---|---|---|---|
| 8K | 8,990 | 16.7 | PASS | 64/64 PASS | 64/64 PASS |
| 16K | 18,123 | 32.8 | PASS | 128/128 PASS | 128/128 PASS |
| 32K | 36,241 | 129.5 | PASS | 256/256 PASS | 256/256 PASS |
| 64K | 71,790 | 363.3 | **FAIL** | 510/512 FAIL (99.61 %) | 510/512 FAIL (99.61 %) |
| 128K | 128,090 | 833.6 | PASS | 1022/1024 PASS (99.8 %) | 1021/1024 FAIL (99.7 %) |
| 192K | 192,166 | 957.1 | **FAIL** | 1470/1536 FAIL (95.7 %) | 1456/1536 FAIL (94.8 %) |
| 256K | 256,249 | 778.6 | **FAIL** | 1403/2048 FAIL (68.5 %) | 1410/2048 FAIL (68.8 %) |
| 384K | 384,472 | 1020.3 | **FAIL** | 1254/3072 FAIL (40.8 %) | 1587/3072 FAIL (51.7 %) |

- Comparing with the earlier single-depth 192K run (old 3 arms: 1407 / 1203 / 1255 of 1536): same ~95 % band, now two-effort ladder.
- Speed footer (cold-prefill arm pp/tg t/s): 8K 7,795/240.9 · 16K 8,438/239.5 · 32K 8,786/193.9 · 64K 8,769/175.6 ·
  128K 8,755/170.5 · 192K 8,678/184.3 · 256K 8,580/180.9 · 384K 8,108/168.0.
- Source: `results/needle-ladder-qwen4-35b-a3b-fp4local-20261230-165316/` (summaries + grades under `ladder/`, raw excluded).
- The earlier single-depth 192K arms and 4-panel plot are superseded; old PNG removed.

![needle miss rate 8K-384K](ladder/missrate.png)
