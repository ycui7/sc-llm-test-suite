# 2026-12-30 — qwen38fn-fp4local (gx10 FLARE gb10 TP=2, self-export) — 384K common-word needles + 512K qualification

- Served id: `qwen38fn-fp4local` · base URL `http://gx10-f9e3.tail689390.ts.net:8000/v1` (engine-direct, gx10 pair)
- Core: self-exported from `nvidia/Qwen3.8-Flash-Next-FP4-Local` rev `b9ce18a6` + YaRN ×2 config (rope_parameters,
  512K), `abi:flare` cache entry `gb10-tp2-202612301039`, deployment `gb10-tp2-cluster` (ranks [0,1]), ctx **524,288**,
  prefill 4096, max_active 32, queue 128, vocab 248320. Single copy on head `~/hyperflare/qwen38fn-fp4local-512k-gb10`
  (103 G), exported ro over the RoCE rail to worker. Signer = Local development signer, namespace `local-development`,
  fingerprint `431e767986e9f64c63380db1638f2594a1528a2cb70dcd0df77a228d64defecf` (verified at boot: "Signing key accepted").
- Export build: `ignition export` inside `vllm-node:latest`, TP2 over fabric TCP, `--autotune-effort off`
  (heuristic kernels only; default tuning race crashes upstream on `prefill4096.ple.convolution`), 114 graphs /
  7697 kernels, export 655 s + 103 G publish. Host-process export is blocked: `/usr/bin/flare` is the docker-exec shim.
- Lane: `lane_boot_hf.sh qwen38fn` → `flare orbit run … --memory-limit 62G --kv-cache-limit 1048576 --max-concurrency 8
  --mtp-draft-tokens 5 --embedding-table-storage disk --prefix-cache-memory 0` (rank containers
  `flare-qwen38fn-fp4local-rank{0,1}`; worker reads the core over NFS).
- Boot (measured): per GPU **41.62 GiB loaded** (rank0) / 41.40 GiB (rank1); cache budget 18.21/18.43 GiB of 62 GiB limit;
  **Allocate cache 7.8 GiB = 1,048,576 KV tokens** (16384 pages, 113 snapshot slots, "limited by token limit");
  embedding tables disk 26.83 GiB (2048 MiB row cache); startup 330.7 s / 329.3 s; MemAvailable 63 GiB (head) / 61 GiB (worker).
- Ops target: 512K context (3/4 = 384K needle depth); KV pool 1M tokens verified.
- Suite HEAD: `08486fb` (sc-llm-test-suite, pulled before run)
- Source: `results/hf-qwen38fn-512k-20261230-025604/` (copied here; raw text excluded)
- Temperature 1.0, thinking on (suite default).

## Gate table (run_all + manual)

| gate | result | detail |
|---|---|---|
| endpoint | PASS 3/3 | models list, chat, stream |
| coherence | PASS 11/11 | arith-add answer `1111111110` accepted |
| tool-leak | PASS 3/3 | 0 leaks |
| tool file round-trip | PASS | streamed + non-streamed |
| multiturn | PASS 6/6 | preserve_thinking C4–C4c OK |
| prefix-cache | PASS 5/5 | cold ttft 16.64 s → warm 0.16 s; cached 81070/81075; cold cached=0 |
| speed | FAIL 2/3 | pp 2.69K tok/s; tg c1 83.3 t/s, c2 agg 119.5 t/s (1.44×, gate needs >1.5×), c2 req 61.3; c4 missing (bench aborted early) |
| table-alignment | INFO | |
| needle full 8K–384K ladder (`run_needle_length_ladder.py`) | **FAIL 6/8** | 8K–192K PASS; 256K FAIL (medium 2012/2048, xhigh 1418/2048); 384K FAIL (medium 1993/3072, xhigh 1262/3072) |
| needle 32K warm rerun (256) | PASS | 256/256, ttft 7.67 s, tg 116.5 t/s, pp 4731 |

## Full 8K–384K ladder (2026-12-30 15:21–16:50 PT)

- Command: `scripts/needle_ladder_only.sh qwen38fn-fp4local 524288 all "<title>" xhigh,medium,low` → suite
  `run_needle_length_ladder.py` (suite HEAD `d876fca`; final PNG replotted with speed-footer commit `da99850`).
- Effort list forced: the qwen38fn lane is **HyperFlare** (`flare 0.7.11`, image `flare-qwen4-fp4local:lane-0.7.11-eo`), not TensorFold.
  FLARE does not advertise efforts in `/v1/models` for this core, and its 400 body says "Supported types are xhigh (default), medium, and low" —
  the suite's discovery regex matches "supported efforts are", so it missed this message → passed `--effort-list xhigh,medium,low` (low below suite floor, skipped).
- Result: **FAIL 6/8 rungs PASS** (failed 256K, 384K; miss tolerance 0.25 %).

| rung | prompt tok | elapsed s | rung verdict | medium | xhigh |
|---|---|---|---|---|---|
| 8K | 8,990 | 47.7 | PASS | 64/64 PASS | 64/64 PASS |
| 16K | 18,123 | 177.2 | PASS | 128/128 PASS | 128/128 PASS |
| 32K | 36,241 | 298.6 | PASS | 256/256 PASS | 256/256 PASS |
| 64K | 71,790 | 361.0 | PASS | 512/512 PASS | 512/512 PASS |
| 128K | 128,090 | 1054.3 | PASS | 1023/1024 PASS | 1020/1024 FAIL |
| 192K | 192,166 | 899.8 | PASS | 1536/1536 PASS | 1536/1536 PASS |
| 256K | 256,249 | 1446.1 | **FAIL** | 2012/2048 FAIL (98.2 %) | 1418/2048 FAIL (69.2 %) |
| 384K | 384,472 | 1068.5 | **FAIL** | 1993/3072 FAIL (64.9 %) | 1262/3072 FAIL (41.1 %) |

- Speed footer (cold-prefill arm pp/tg t/s): 8K 4,487/110.1 · 16K 4,731/132.4 · 32K 4,776/130.2 · 64K 4,703/127.8 ·
  128K 4,650/114.2 · 192K 4,617/115.9 · 256K 4,624/107.5 · 384K 4,449/118.3.
- Source: `results/needle-ladder-qwen38fn-fp4local-20261230-152123/` (rung summaries + grades copied under `ladder/`, raw excluded).
- The earlier single-rung 384K run (output-bound arms, 4-panel plot) is superseded and its PNG removed.

![needle miss rate 8K-384K](ladder/missrate.png)


## Side-by-side vs qwen4-35b-a3b-fp4local (both HyperFlare 0.7.11 TP2, same 8K–384K ladder)

![qwen38fn vs qwen4-35b fp4local side by side](qwen38fn_vs_qwen4-35b_fp4local_side_by_side.png)

Recall comparison (missed %, lower is better):
- 8K–64K: qwen38fn 0.00 % (both efforts; PASS); qwen4 0.00 % to 64K, then 0.39 % (FAIL at 64K).
- 128K: qwen38fn 0.10 % medium / 0.39 % xhigh; qwen4 0.20 % high / 0.29 % xhigh (both PASS rung).
- 192K: qwen38fn 0.00 % / 0.00 % PASS; qwen4 4.30 % / 5.21 % FAIL — qwen38fn wins by ~4–5 pp.
- 256K: qwen38fn 1.76 % medium / 30.76 % xhigh; qwen4 31.49 % / 31.15 % — qwen38fn medium far better, xhigh equal to qwen4.
- 384K: qwen38fn 35.12 % medium / 58.92 % xhigh; qwen4 59.18 % high / 48.34 % xhigh — both far below pass; medium holds up better, xhigh inverts against qwen4 high/xhigh.
- Speed: qwen4 is faster (pp ~7.8–8.8K vs 4.4–4.8K; tg ~168–241 vs 108–132 t/s).
