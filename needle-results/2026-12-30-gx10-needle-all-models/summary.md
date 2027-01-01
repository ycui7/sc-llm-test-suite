# 2026-12-30 — needle combined overview (7 models, 7 plots)

One figure, 7 panels (2-col x 4-row grid), full 8K–384K ladders. Measured points only;
run-without-result is a 100% hollow point connected to its curve; a rung that did not run is omitted.

| panel | model / variant | engine | ctx | ladder |
|---|---|---|---|---|
| 1 (row 1 left) | deepseek-v4.1-flash 2.35bpw-trellismx | HyperFlare 0.7.7 TP2 | 1M | 8/8 PASS (384K via max 0.03 %) |
| 2 (row 1 right) | GLM-5.3-Flash-FP4-Local | HyperFlare 0.7.11 TP2 | 1M | interim: 7/8 rungs + 384K high 0.03 %; 384K max arm in flight (NA) |
| 3 (row 2 left) | qwen4-35b-a3b-bf16 | vLLM eugr vllm-node TP2 c3 | 1M | FAIL 5/8 (192K, 256K, 384K) |
| 4 (row 2 right) | qwen4-35b-a3b-fp4local (QAD FP4-Local) | HyperFlare 0.7.11 TP2 | 1M | FAIL 4/8 (64K, 192K, 256K, 384K) |
| 5 (row 3 left) | qwen38fn-fp4local | HyperFlare 0.7.11 TP2 | 512K | FAIL 6/8 (256K, 384K) |
| 6 (row 3 right) | NemoChonk-Nano-95B-A7B [MXFP4] | SGLang v3.5.0 b850p TP2 (HiCache 8GB/rank) | 1M | FAIL 3/8 (64K, 128K, 192K, 256K, 384K) |
| 7 (row 4 left) | Muse-Glimmer-1.5-30B [NVFP4-QAD] | vLLM 0.36.0rc1 TP2 + DFlash-2 k=15 | 1M | FAIL 7/8 (384K: medium 3.90 %, high 26.50 %, xhigh 3.32 %) |

Source dirs per panel: `needle-results/2026-12-30-ds41f-23bpw-qad-gx10-1m/ladder`, `results/needle-ladder-glm53f-fp4local-20261230-204752/ladder`, `needle-results/2026-12-30-qwen38fn-fp4local-512k/ladder`, `needle-results/2026-12-30-qwen4-35b-a3b-fp4local-256k/ladder`, `needle-results/2026-12-30-qwen4-35b-a3b-bf16-1m/ladder`, `results/b850p-lechonk-nano-95b-20261231-014458/ladder`, and `results/b850p-muse-glimmer-15-nvfp4-20261231-151410/ladder`.

Muse panel added 2026-12-31; figure regenerated with the not-run-omission / run-without-result-100%-miss semantics (`gx10_needle_all_models_7_plots.png`). The 6-panel file remains as history.
