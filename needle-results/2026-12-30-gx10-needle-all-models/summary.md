# 2026-12-30 — gx10 needle combined overview (5 models, 6 plots)

One figure, 6 panels (2-col x 3-row grid), full 8K–384K ladders with continuous curves; NA rungs connect at 100% (hollow).

| panel | model / variant | engine | ctx | ladder |
|---|---|---|---|---|
| 1 (row 1 left) | deepseek-v4.1-flash 2.35bpw-trellismx | HyperFlare 0.7.7 TP2 | 1M | 8/8 PASS (384K via max 0.03 %) |
| 2 (row 1 right) | GLM-5.3-Flash-FP4-Local | HyperFlare 0.7.11 TP2 | 1M | interim: 7/8 rungs + 384K high 0.03 %; 384K max arm in flight (NA) |
| 3 (row 2 left) | qwen4-35b-a3b-bf16 | vLLM eugr vllm-node TP2 c3 | 1M | FAIL 5/8 (192K, 256K, 384K) |
| 4 (row 2 right) | qwen4-35b-a3b-fp4local (QAD FP4-Local) | HyperFlare 0.7.11 TP2 | 1M | FAIL 4/8 (64K, 192K, 256K, 384K) |
| 5 (row 3 left) | qwen38fn-fp4local | HyperFlare 0.7.11 TP2 | 512K | FAIL 6/8 (256K, 384K) |
| 6 (row 3 right) | NemoChonk-Nano-95B-A7B [MXFP4] | SGLang v3.5.0 b850p TP2 | 1M | FAIL 3/8 (64K, 128K, 192K, 256K, 384K) |

Source dirs per panel: `needle-results/2026-12-30-ds41f-23bpw-qad-gx10-1m/ladder`, `2026-12-30-qwen38fn-fp4local-512k/ladder`, `2026-12-30-qwen4-35b-a3b-fp4local-256k/ladder`, `2026-12-30-qwen4-35b-a3b-bf16-1m/ladder`, live glm53f `results/needle-ladder-glm53f-fp4local-20261230-204752/ladder` (384K high from grade JSON; max pending), and b850p chonk `results/b850p-lechonk-nano-95b-20261231-014458/ladder`.
