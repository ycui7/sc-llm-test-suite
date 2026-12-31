# 2026-12-30 — qwen4-35b-a3b-bf16 (gx10 vLLM eugr TP=2 c3) — full 8K–384K ladder + qad-vs-bf16 degradation

- Served id: `qwen4-35b-a3b-bf16` · base URL `http://gx10-f9e3.tail689390.ts.net:8000/v1` (engine-direct, gx10 pair)
- Weights: `/home/ycui/models/Qwen4-35B-A3B-bf16` (106 G copied from head `~/ext2/model/Qwen/Qwen4-35B-A3B-bf16` 18:03→18:24 PT; `CP-RC=0`).
- Lane: `launch_qwen4_bf16_tp2_c3.sh` → eugr recipe `qwen4-35b-a3b-bf16-tp2-eugr.yaml`, image `vllm-node:latest`
  sha `e27f0fa31b36…`, TP=2, 1M ctx, MTP3, `max_num_seqs 3`, `max_num_batched_tokens 4096`, `gpu_memory_utilization 0.65`,
  fp8 KV, `--load-format instanttensor`, earlyoom; containers `vllm-qwen4-35b-a3b-bf16-eugr-tp2-1m-mtp3-c3` on both nodes.
  Boot hurdle: worker had a stale NFS mount of the archived path + export line auto-commented `# VANISHED`; restored
  `/etc/exports.d/qwen4-bf16.exports`, reloaded nfs-server, remounted worker. MemAvailable ~33 GiB; head 85 G free;
  worker flare cache wiped (386 G free).
- Suite HEAD: `5927700` (+ `--replot` with speed footer). Effort list forced `high,xhigh` (same two efforts as qwen4
  fp4local; vLLM accepts none/minimal/low/medium/high/xhigh/max but does not self-report through suite discovery).
- Source: `results/needle-ladder-qwen4-35b-a3b-bf16-20261230-182956/` (summaries + grades under `ladder/`, raw excluded).

## Ladder — FAIL 5/8 rungs PASS (failed 192K, 256K, 384K; tolerance 0.25 %)

| rung | prompt tok | elapsed s | rung verdict | high | xhigh |
|---|---|---|---|---|---|
| 8K | 8,990 | 37.4 | PASS | 64/64 PASS | 64/64 PASS |
| 16K | 18,123 | 87.2 | PASS | 128/128 PASS | 128/128 PASS |
| 32K | 36,241 | 142.1 | PASS | 256/256 PASS | 256/256 PASS |
| 64K | 71,790 | 722.1 | PASS | 511/512 PASS (99.80 %) | 511/512 PASS (99.80 %) |
| 128K | 128,090 | 904.5 | PASS | 1024/1024 PASS | 1022/1024 PASS (99.80 %) |
| 192K | 192,166 | 1688.6 | **FAIL** | 1523/1536 FAIL (99.15 %) | 1504/1536 FAIL (97.92 %) |
| 256K | 256,249 | 1929.9 | **FAIL** | 1939/2048 FAIL (94.68 %) | 1925/2048 FAIL (93.99 %) |
| 384K | 384,472 | 2262.4 | **FAIL** | 2003/3072 FAIL (65.20 %) | 1615/3072 FAIL (52.57 %) |

- Speed footer (cold-prefill arm pp/tg t/s): 8K 5,044/102.8 · 16K 5,108/101.2 · 32K 5,055/102.0 · 64K 4,881/97.6 ·
  128K 4,828/97.3 · 192K 4,644/97.3 · 256K 4,541/95.5 · 384K 4,226/94.8.

![needle miss rate 8K-384K bf16](ladder/missrate.png)

Side-by-side QAD vs BF16 (both 8K–384K, efforts high/xhigh, per-panel speed footer):

![qwen4 needle QAD vs BF16 side by side](qwen4_needle_qad_vs_bf16_side_by_side.png)

## QAD FP4-Local vs BF16 on the same suite ladder (qwen4-35b-a3b)

qad = `needle-results/2026-12-30-qwen4-35b-a3b-fp4local-256k/ladder/ladder.json` (same suite HEAD, same ctx 1,048,576, same efforts).
Recall = strict_recall/n_expected; Δ = qad − bf16 recall (percentage points).

| rung | high bf16 | high qad | Δ pp | xhigh bf16 | xhigh qad | Δ pp |
|---|---|---|---|---|---|---|
| 8K | 64/64 100 % | 64/64 100 % | 0.00 | 64/64 100 % | 64/64 100 % | 0.00 |
| 16K | 128/128 100 % | 128/128 100 % | 0.00 | 128/128 100 % | 128/128 100 % | 0.00 |
| 32K | 256/256 100 % | 256/256 100 % | 0.00 | 256/256 100 % | 256/256 100 % | 0.00 |
| 64K | 511/512 99.80 % PASS | 510/512 99.61 % FAIL | **−0.20** | 511/512 99.80 % PASS | 510/512 99.61 % FAIL | **−0.20** |
| 128K | 1024/1024 100 % | 1022/1024 99.80 % PASS | −0.20 | 1022/1024 99.80 % PASS | 1021/1024 99.71 % FAIL | −0.10 |
| 192K | 1523/1536 99.15 % | 1470/1536 95.70 % | **−3.45** | 1504/1536 97.92 % | 1456/1536 94.79 % | **−3.13** |
| 256K | 1939/2048 94.68 % | 1403/2048 68.51 % | **−26.17** | 1925/2048 93.99 % | 1410/2048 68.85 % | **−25.14** |
| 384K | 2003/3072 65.20 % | 1254/3072 40.82 % | **−24.38** | 1615/3072 52.57 % | 1587/3072 51.66 % | −0.91 |

- **Readout**: qad matches bf16 to 128K (≤0.2 pp, but 64K already fails because tolerance allows only 1 miss; qad misses 2).
  Degradation grows sharply at 192K (~−3 pp), peaks at **256K (≈ −26 pp recall at both efforts)** and **384K high (−24.4 pp)**;
  at 384K xhigh the two are nearly equal (−0.9 pp) — both efforts sit far below pass at 384K in bf16 itself (65.2 % / 52.6 %).
