# sc-llm-test-suite

A rudimentary collection of basic test scripts to qualify a local model
serving. Zero third-party dependencies (Python 3 stdlib only — including the
corpus generator under `corpus-gen/`); talks to any OpenAI-compatible
endpoint (vLLM, sglang, llama-server, or a gateway).

## Qualification routine

Each routine is a standalone script. All share the same CLI:

```
--base-url   REQUIRED via env QC_BASE_URL or the flag — the fleet gateway
             URL is deliberately not committed
--model      default: first id from /models
--api-key    default from env QC_API_KEY (never hardcode keys in scripts —
             read them from a chmod-600 file, e.g. ~/.config/qc/apikey)
--max-tokens default 32768                     (thinking models empty
             `content` on small budgets — never lower this below 4096)
--save-result  write JSON summary to a path
```

`run_all.py` runs the numbered checks in gate order (see below).

| # | Script | What it checks | Pass bar |
|---|--------|----------------|----------|
| 1 | `test_endpoint.py` | `/models` up, model registered, minimal chat answers | 3/3 |
| 2 | `test_coherence.py` | deterministic temp-0 tasks: arithmetic, word problem, syllogism (no overreach), JSON copy, primes, instruction following, safety refusal, self-consistency x3, 150-word generation | all green |
| 3 | `test_tool_leak.py` | plain question *with tools in schema* → prose, no tool-JSON/prompt-echo leak; required tool → well-formed call; tool result consumed | 3/3 |
| 4 | `test_multiturn.py` | agentic loop: single-tool offset compose, 3-turn context persistence, two-tool arithmetic difference (deterministic fake backends), plus **C4: three tool-calling rounds in one conversation with `chat_template_kwargs {enable_thinking, preserve_thinking}` on and the thinking block replayed as `reasoning_content` on rounds 2 and 3** | 6/6 |
| 5 | `test_prefix_cache.py` | prefix caching really works: one fresh-nonce prompt sent 3x, req2 TTFT < req1/2 + cached-token evidence (`usage.prompt_tokens_details.cached_tokens`; counter gate skipped — TTFT delta carries the verdict — when the engine's parser reports details as null, e.g. DS4F). Engines with no prefix cache FAIL | PASS |
| 6 | `test_needles.py` | needles (unique word + random number, pinned seed) UNIFORMLY embedded in a public-domain-novel story haystack (`corpus/`, see `fetch_corpus.sh`), distributed from the start up to min(2/3 ctx, 512K); output room reserved (loud abort if it cannot fit); chars/token calibrated from a low bootstrap to a fixed point; ALL needles must return in ONE inference; ctx<=64K -> 1024 needles, else 2048; misses draw the `qc_hist.py` box chart; `--reasoning-effort` passthrough for engines that ignore `chat_template_kwargs` | 2048/2048 (1024/1024 at ctx<=64K) |
| 7 | `test_speed.py` | pp2048 / tg512 @ concurrency 1,2,4 via llama-benchy (discovered via `QC_BENCHY` / `~/.venv/bin` / PATH; fallback: stdlib round-robin, directional only) **plus the concurrency-scaling gate (2026-11-26): aggregate tg at c2 must EXCEED 1.5x c1, else the endpoint serializes → bench aborts, FAIL** | table recorded + gate PASS |
| 8 | `test_table_alignment.py` | **INFORMATIONAL, no pass/fail**: model generates one ASCII table (unequal column widths, unique variable-length cell content); the probe counts table lines whose delimiter positions deviate from the majority pattern and reports the misaligned count (plus rows, columns, column widths, duplicate cells) | count reported, never gates |

## Named corpus tests and the consistency gate (opt-in, added 2026-12-17)

Run directly, or via `run_all.py --with-needles-v2 --with-consistency` (they
stay out of the default battery so its runtime and verdict keep their
existing meaning; the consistency gate is ordered **before every needle set**
because it needs an idle lane and its T=0 short prompt is the cheap pp/tg
baseline the heavy arms are compared against). Corpora are **vendored** in
`corpora/` with sha256 pinned in `test_needles_v2.NAMED_TESTS`; the client
verifies the sha **before** any engine call and aborts on mismatch.
`test_needles_v2.py --list-tests` prints the registry.
For a single clean miss-rate plot across the whole 8K–384K axis, use
`run_needle_length_ladder.py` (default `--lengths` is
`8k,16k,32k,64k,128k,192k,256k,384k`; quick 8K–64K rungs skip the 32K pretest,
which applies only to calibrated ladder rungs).

TIMING (2026-12-17): the request is **streamed by default** (qc_stream --
the suite's ONE timing style) and every arm/repeat persists `pp_tps =
prompt_tokens/ttft_s` and `tg_tps = completion_tokens/(total_s-ttft_s)`
alongside the raw timers (`ttft_s`, `total_s`, `decode_s`, token counts,
`cached_tokens`), printed on the verdict line so the derivation is auditable.
`--no-stream` keeps the legacy non-streaming body (then pp/tg are null, never
faked from round-trip time). `tensorfold:num_requests_running == 0` is read
from `/metrics` before every timed send and re-read after: a busy lane is
waited out (`--idle-timeout`, never killed); a persistently busy lane aborts
the arm (`LANE_BUSY_TIMEOUT`, exit 7); an arm whose after-read shows a
co-tenant carries `timing_valid: false`. `--repeats N` runs N timed arms
(run_all's v2 steps use 3) and the summary adds mean/sd/min/max of pp/tg.

GRADING CONTRACT (2026-12-18): recall and the verdict come from the assistant
**content** stream only (the verified-good grader at HEAD
`test_needles_v2.py:448/:508`). `reasoning_content` is parsed as an auditable
DIAGNOSTIC (`found_in`, `answer_omission`, `recall_union`) that never feeds
the basis; a runtime cross-check aborts with `GRADER_STREAM_MISMATCH`
(exit 9) if the two content parses ever disagree.

PASS CRITERION (owner directives 2026-12-30; 0.25% update): at most 0.25% of
needles may be missing/wrong (`missed * 400 <= n_expected`), with zero
fabricated and zero duplicates. For the vendored corpora: 64/128/256 needles
allow 0 missed; 512 allows 1; 1024 allows 2; 1536 allows 3; 2048 allows 5;
3072 allows 7. `wrong_value` counts as a miss; fabricated and duplicate output
still fail.

| Test name | Script / flags | What it checks | Pass bar |
|-----------|----------------|----------------|----------|
| `common-word-needle-retrieval` | `test_needles_v2.py --test common-word-needle-retrieval` | 2048 two-common-word needles (`corpus-2048-common-key-s314159.json`, sha256 `80281064…9f21`; answer value separate, duplicate pairs filtered) in the story haystack; reports recall / absent / fabricated / duplicates + per-position decile table; token-accounting gate: parsed text vs `usage.completion_tokens` must agree within 20% or the run **fails loudly** (a grader that read only `content` once reported 10,555 tokens on a 98,223-token request). Raw `content` AND `reasoning_content` AND the full raw response are persisted with every grade (N1-N5 lesson) | at most 0.25% of needles missing/wrong (`missed * 400 <= n_expected`), zero fabricated, zero duplicates |
| `codeword-needle-retrieval` | `test_needles_v2.py --test codeword-needle-retrieval` | same harness on `corpus-maxcodeword-tokens-s5150.json` (sha256 `a3b426ff…d34a`): 2048 codewords stratified uniform over engine token count 5..64; additionally reports a **miss-rate-by-token-length-bin table** (bins of 8 with denominators) and the decile table | same 0.25% missing/wrong bar, zero fabricated/duplicates |
| temperature-0 consistency | `test_consistency.py` | ~32768-token prompt calibrated via `/v1/tokenize` (**hard gate: final `prompt_tokens` within 32768 ±3%**), sent 3x at `temperature=0` with thinking on and `max_tokens>=4096` (floor enforced); PASS only if all three responses match **byte-exactly** — sha256 of `content` and of `reasoning_content` compared separately, token counts recorded per repeat but carry zero decision weight; reports count of repeats identical to the first | PASS iff 3/3 byte-identical |

⚠️ Read `NOTES.md` before quoting the consistency verdict as
"deterministic": temperature=0 is greedy decoding; a determinism claim needs
the engine's own deterministic switch, batch-size 1 on an exclusive lane, and
an exact per-request seed (the script pins seed=42 unless `--no-seed`).

## Standalone gates and helpers (not in `run_all.py` order)

| Script | Purpose |
|--------|---------|
| `test_temperature_probe.py` | **Temperature-honoring probe** (added 2026-12-18): one pinned prompt (calibrated via `/v1/tokenize`), no seed field, thinking on, sent `--repeats` times per temperature across `--temps` (default 0.01,1.0) on an idle lane; PASS (`TEMPERATURE_HONORED`, exit 0) iff **zero** (content_sha, reasoning_sha) pairs collide ACROSS temperatures — a full generation matching byte-for-byte at two temperatures means the engine ignored the field (it already ignores `model`), which voids every 'operating condition' claim. Every shot also yields pp/tg. The wire tests prove the client SENDS temperature; this probe is the only thing that measures whether the engine ACTS on it |
| `qc_4b_tool_file.py` | **Gate 4b** (fleet rule 2026-10-13): real tool round trip reading a canary file from disk — model → tool_call → execute → tool result → final answer; asserts every required schema property is present with correct types, streamed deltas reassemble to the same arguments. Single-call smoke tests pass while real harness schemas fail — this gate catches that |
| `test_ssd_restore.py` | SSD KV-restore coherence gate (GB10/LMCache): cold phase → engine restart → warm phase must show ttft_cold/ttft_warm >= 10, warm answer identical to cold (temp-0), needle recall exact. Run `--phase cold`, restart engine, `--phase warm --expect <cold.json>` |
| `grade_needles_offline.py` | regrade a saved needle answer three ways (strict / tolerant / presence) so a FAIL is attributable without rerunning |
| `qc_coverage.py` | from a real run's `needles.json` + answer: per-depth-bin placed-vs-found chart proving a 2048/2048 came from a genuinely full-context pass |
| `qc_hist.py` | box-drawn missed-needles histogram (spec: `REQUIREMENTS_histogram.md`); `--demo` for the synthetic render |
| `qc_stream.py` | streaming chat helper with ttft/pp/tg telemetry + SSE idle-stall watchdog |
| `battery_glm53_exl3.sh` | example full battery for one lane (all traffic via the gateway, zero interference); key read from `~/.config/qc/apikey`, gateway from `QC_BASE_URL` |
| `battery_glm53f_exl3_tf.sh` / `battery_glm53f_variant.sh` | example full batteries for other lanes; node addresses and model ids come from env |
| `test_smoke.sh` | minimal bash ping (endpoint + PONG) for quick checks |

## Full run

```bash
export QC_BASE_URL=https://<gateway-host>/v1   # fleet gateway (not committed)
python3 run_all.py --model <served-model-id> --ctx 1048576
# quality-only (skip the speed bench):
python3 run_all.py --model <served-model-id> --ctx 1048576 --skip speed
```

`run_all.py` runs the checks in gate order, writes per-check JSON plus
`verdict.json` to `results/<timestamp>/`, and exits 0 only if everything
passes (`VERIFIED`) — any FAIL means the deployment is NOT verified.
`table-alignment` is reported as INFO and never gates the verdict.

## House rules baked into these scripts

- ALL AI traffic goes through the fleet gateway (the gateway URL is
  deliberately not committed here — supply it via `QC_BASE_URL` or
  `--base-url`); benchmark the raw engine endpoint only when the raw numbers
  are what's under test.
- Probes run at `max_tokens=32768` (4K hard floor): reasoning models burn the
  budget in thinking and return empty content on tiny caps. Exception:
  `test_needles_v2.py` sends **no** `max_tokens` at all — the engine/model
  decides the upper limit (owner directive 2026-12-30; requester-side caps
  caused false `finish=length` / empty-content failures).
- API keys live in chmod-600 files (`~/.config/qc/apikey`), never in scripts;
  pass `--api-key "$(cat ~/.config/qc/apikey)"`.
- Needles are random-unique (unique word + unique number, no shared words,
  pinned seed) — ungamable by pattern completion.
- Bench at the tested depth (needles: min(2/3 ctx, 512K)), cold page cache on
  the serving node (`drop-caches` immediately before launch on
  unified-memory nodes),
  and zero interference during speed runs (launch, wait for exit, then read).
- A tool-qualification PASS requires the real file round trip (gate 4b), not
  just a schema-valid single call.
- `test_multiturn.py` C4 talks to the **engine directly**: `chat_template_kwargs`
  (`enable_thinking`, `preserve_thinking`) are not forwarded by the gateway on
  plain chat, so the preserve-thinking round trip can only be qualified on the
  engine endpoint. Flags: `--no-preserve-thinking` (control run, thinking is not
  replayed), `--allow-no-reasoning` (waive C4c for a non-thinking model),
  `--think-kwargs '<json>'` (template-kwarg override).

## Needle qualification plot (owner directive 2026-12-30)

The needle test's qualification deliverable is the **miss rate vs context length
plot covering 8K–384K** — run the full context ladder and take its `missrate.png`.
**Never run a single rung alone as the qualification needle test (no 384K-only run).**

```
python3 run_needle_length_ladder.py --base-url <url>/v1 --model <id> --api-key none \
    --ctx <ctx> --out-dir <results>/ladder --plot-title "<vendor/repo [quant] [ctx]>"
# -> <results>/ladder/missrate.png, ladder.json, one JSON+log per rung
#    (PNG footer also reports pp/tg speed per rung from saved arm timings)

# re-render the plot later from saved results (NO engine calls):
python3 run_needle_length_ladder.py --replot --out-dir <results>/ladder [--plot-title "..."]
```

The four-panel `plot_needles_v2.py` figure has been REMOVED from the suite (owner
directive 2026-12-30). `missrate.png` from the context ladder is the only needle
plot this suite produces.

**Not run vs run without result (owner directive 2026-12-31):** a test that ran but
produced no scored result (`EMPTY_CONTENT`, unscored, or a ladder run with no result
JSON) is classified as a **100% miss** sample — hollow marker at 100%, connected to
its curve. A context that did **not run** is classified **not run** and its data
point is omitted — no NA marker, no synthetic 100% point, no curve segment. The
8K–384K axis ticks still always show.
