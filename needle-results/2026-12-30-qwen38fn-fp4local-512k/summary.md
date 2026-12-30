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
| needle 384K (3072 common-word, 3 arms) | FAIL | 1123 / (arm1 fatal) / 1365 of 3072 (36.6% / 44.4%) |
| needle 32K warm rerun (256) | PASS | 256/256, ttft 7.67 s, tg 116.5 t/s, pp 4731 |

## Common-word needle arms (prompt 384,472 / 384,559 / 384,562 tok, ctx 524,288)

| arm | strict recall | missed | fab | wrong | dups | ttft s | tg t/s | pp t/s | total s | out tok | reasoning tok | cached |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 1123/3072 (36.6%) | 1949 | 0 | 0 | 0 | 85.758 | 119.74 | 4484.2 | 338.5 | 30269 | 17198 | 42 |
| 1 | fatal `empty_content` | — | — | — | — | — | — | — | 421 (86,238 reasoning chars) | — | — | — |
| 2 | 1365/3072 (44.4%) | 1707 | 0 | 0 | 0 | 86.030 | 104.88 | 4470.1 | 714.8 | 65946 | 50051 | 42 |

- Both valid arms print the needle list front-to-back and **stop early**: deciles 0–3 clean, dec4 100% (arm0) / 52.1% (arm2),
  dec5–9 **100% missed** → recall is bounded by output length, not retrieval misses (answer_omission=0, no wrong values,
  no fabrications). Mean recall 1244.0 (sd 121.0); pp 4477.15 (sd 7.05); tg 112.31 (sd 7.43).
- Arm 1 emitted only reasoning (86K chars) and stopped with empty content (no requester max_tokens cap) → fatal, excluded.
- 32K warm: 256/256 strict, 0 absent, dec0 only.
- Plot: `needles-v2-common.png`.

![needle 384K common-word](needles-v2-common.png)
