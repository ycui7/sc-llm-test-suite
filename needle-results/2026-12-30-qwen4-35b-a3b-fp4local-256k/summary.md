# 2026-12-30 — qwen4-35b-a3b-fp4local (gx10 FLARE gb10 TP=2) — 192K common-word needles + 256K qualification

- Served id: `qwen4-35b-a3b-fp4local` · base URL `http://gx10-f9e3.tail689390.ts.net:8000/v1` (engine-direct, gx10 pair)
- Core: nvidia/Qwen4-35B-A3B-FP4-Local `gb10`, deployment `gb10-tp2-cluster` (ctx 1,048,576 native), single copy on head
  `~/hyperflare/qwen4-35b-a3b-fp4local-gb10` (56 manifest files, 60,677,138,436 B + publisher.json), all 4 deployments kept on disk
  (FLARE stats every manifest payload). Signature verify: 4 signatures OK (publisher nvidia, fp 52e4c188…).
- Lane: `flare orbit run … --memory-limit 44G --kv-cache-limit 1048576 --max-concurrency 8 --mtp-draft-tokens 7`,
  containers `flare-qwen4-35b-a3b-fp4local-rank{0,1}` (host net, `/dev/infiniband`).
- Boot (measured): load 15.53 GiB/GPU (rank0) + 15.81 GiB (rank1); Plan cache budget 26.30/26.02 GiB;
  **Allocate cache 5.9 GiB = 1,048,576 KV tokens** (5.9 KiB/token, "limited by token limit"); startup 13.7 s / 12.3 s;
  MemAvailable after boot ≈ 91 GiB of 121.6.
- Ops target: 256K context (3/4 = 192K needle depth); KV pool 1M tokens verified.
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
| needle 192K (1536 common-word, 3 arms) | FAIL | 1407 / 1203 / 1255 of 1536 (91.6% / 78.3% / 81.7%) |
| needle 32K warm rerun (256) | PASS | 256/256, ttft 4.11 s, tg 174.4 t/s |

## Common-word needle arms (prompt 192,166 tok, ctx 262,144)

| arm | strict recall | missed | fab | wrong | dups | ttft s | tg t/s | pp t/s | total s | cached |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 1407/1536 (91.6%) | 129 | 0 | 1 | 0 | 22.235 | 199.79 | 8645.3 | 407.1 | 13 |
| 1 | 1203/1536 (78.3%) | 333 | 1 | 1 | 0 | 22.337 | 173.73 | 8605.4 | 448.0 | 13 |
| 2 | 1255/1536 (81.7%) | 281 | 0 | 0 | 0 | 22.126 | 191.71 | 8687.8 | 654.1 | 13 |

- Failures cluster in mid-depth deciles (arm0: dec4 18.9%, dec5 36.4%, dec7 12.3%, dec9 8.4%); dec0–3 clean.
- KV-cache stress: 3 cold arms, no warm-evict arms; no duplicates/fabrications except arm1 `daughter-obliged`.
- Plot: `needles-v2-common.png`.
