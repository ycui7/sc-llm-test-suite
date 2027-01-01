# Action log — table-alignment check (2026-10-29)

Requested: add an item to the LLM test suites that asks a model to generate
an ASCII table (multiple columns/rows, unequal column widths, non-repeating
variable-length cells) and reports how many lines are misaligned. No
pass/fail bar — the count is the result.

Followed ub-mode (Make it Work → Make it Right → Practice).

1. 08:16 Explored both suite dirs; `sc-llm-test-suite` is the live git-tracked
   one (tracked on GitHub, personal account). Added the item there, not the frozen
   `llm-test-suites` copy.
2. 08:16 Read qc_common.py, run_all.py, test_coherence.py, README.md to match
   house style (stdlib-only, make_arg_parser, --save-result, qc_* helpers).
3. 08:20 TDD red: wrote tests/test_qc_table.py first (9 behavior tests on the
   pure measurer, no network). Saw it fail for the right reason
   (ModuleNotFoundError: qc_table).
4. 08:22 Wrote qc_table.py — pure measurement, text in / numbers out
   (boundary discipline: the endpoint I/O stays in the test script).
   Design decision: the reference pattern is the MOST FREQUENT delimiter
   pattern (never "the header"), because models deviate anywhere; ties break
   by first appearance so runs are deterministic.
5. 08:24 Two honest test failures, both mine:
   - grid tables (`+---+` borders carry no '|') were excluded from extraction
     → extraction now keeps border lines; delimiter is '+' on a border line,
     '|' on a pipe line. Root cause fixed in the measurer, not the test.
   - my fixture claimed 1 misaligned row but had 2 → fixed the fixture.
6. 08:26 Third failure: rules line `|---|---|` deviates from the data-row
   majority too. Kept the measurer's behavior (misaligned_lines counts every
   deviating table line; misaligned_rows counts only data rows) and pinned
   it with the assertion. Both numbers are reported.
7. 08:27 9/9 unit tests OK.
8. 08:28 Wrote test_table_alignment.py: prompt with the four pinned rules
   (unequal widths, unique cells, variable length, bars lined up), measures
   via qc_table, prints REPORT + JSON, ALWAYS exit 0 (informational).
   Flags: --rows/--columns/--rounds/--seed (pinned seed → reproducible).
9. 08:30 Wired into run_all.py as step 7 with INFORMATIONAL set: verdict shows
   INFO and never gates VERIFIED. README table row 7 added.
10. 08:31 Live end-to-end probe through the fleet gateway on a live lane,
    2 rounds, seed 7 — result appended below.

## End-to-end result

Live through the fleet gateway, model <served-id>,
--rounds 2 --seed 7 (JSON: scratch/table-align-e2e.json):

- round 0: 6 cols, widths [31,7,15,48,10,14], 9 data rows, 0 duplicate
  cells, MISALIGNED LINES 1 (idx [0] — the header row).
- round 1: 6 cols, widths [20,7,13,27,8,26], 9 data rows, 0 duplicate
  cells, MISALIGNED LINES 0.
- REPORT: tables found 2/2 | misaligned lines 1 | misaligned rows 1.

run_all.py integration (endpoint + table-alignment, rest skipped):
verdict shows `table-alignment INFO`, model still VERIFIED, exit 0.
- 2026-11-06: added --reasoning-effort to test_needles.py. Repro: 2048-needle run on a long-context lane stalled at 0/2048 (no SSE chunk >300s; engine thinks silently, ignores chat_template_kwargs). Fix evidence: re-run recall 2048/2048, 0 dup, single inference, 787s (evidence kept in the run log).

# Action log — config hygiene + docs/code sync (2026-11-26)

Followed ub-mode (Make it Work -> Make it Right -> Practice).

1. Scripts now take the serving endpoint from QC_BASE_URL / --base-url and
   fail loudly when unset (qc_common.openai_base, run_all, battery
   ${QC_BASE_URL:?}). Credentials are read from a chmod-600 file
   (~/.config/qc/apikey). llama-benchy is discovered via QC_BENCHY /
   ~/.venv/bin / PATH; scratch default via expanduser.
2. README gate table aligned with run_all STEPS (8 steps incl. prefix-cache
   step 5); standalone gates/helpers documented (qc_4b_tool_file real-file
   round trip, test_ssd_restore, grade_needles_offline, qc_coverage,
   qc_hist, qc_stream).
3. Needle spec text aligned with the 2026-10-05 directive: span =
   min(2/3 ctx, 512K), rule-4 output budget (supersedes the 3/4-window
   wording in README / QUALIFICATION_2H_PLAN / REQUIREMENTS_histogram).
4. test_speed: concurrency-scaling gate — c2 aggregate tg must exceed
   1.5x c1, else the bench aborts early and the gate FAILS.
5. test_coherence: refusal matcher accepts the "not able to" family
   (verified refusals were false-failing).
6. New helper qc_coverage.py: per-depth-bin placed-vs-found chart from a
   real run's artifacts.
7. Verified: unit tests 9/9; py_compile clean.

# Action log — named corpus tests, consistency gate, temperature-forwarding regression (2026-12-17)

Followed ub-mode (Make it Work -> Make it Right -> Practice). Fixture tests
only; no GPU, no container touched; corpora copied read-only from a serving head
node into `corpora/`.

1. Read README/LOG/qc_common/test_needles_v2/run_all/tests to match house
   style before writing anything.
2. Vendored `corpus-2048-common-s42.json` (sha256 263ba3ef…3721 — matches the
   owner-given hash exactly) and `corpus-maxcodeword-tokens-s5150.json`
   (sha256 a3b426ff…d34a, computed on the copied bytes — pinned only after the
   artifact was complete). Registry lives in ONE place:
   `test_needles_v2.NAMED_TESTS`; the sha is verified BEFORE any engine call
   (`verify_corpus_sha`), ad-hoc `--corpus` runs that point at a vendored
   basename are gated too.
3. TDD red: wrote tests/fake_endpoint.py (local fake /v1/tokenize +
   /v1/chat/completions that capture the WIRE body),
   tests/test_needles_v2_named.py, tests/test_payload_forwarding.py,
   tests/test_consistency.py first; saw 27 red for the expected reasons
   (missing NAMED_TESTS/build_chat_payload/qc_consistency, --corpus still
   hard-required).
4. Registered named tests in test_needles_v2.py: `--test NAME` (+
   `--list-tests`, `--api-key`, `--save-result` for run_all uniformity).
   Reports recall/absent/fabricated/duplicates for both; codeword test adds
   token_length_bins (engine-`tokens` field, bins of 8 over 5..64, empty bins
   report miss_rate=None not 0.0) and position_decile_table (miss rate WITH
   denominators — the legacy failures_by_decile counted only misses).
5. Raw-text persistence rule (N1-N5 arms saved only grades and became
   unprovable): `.answer.txt`, `.reasoning.txt` (written even when empty),
   `.raw.json` are written BEFORE any early-exit check can refuse to score;
   grade json carries answer/reasoning sha256 + artifact paths.
6. Grader-blind-spot gate (today's incident: a grader reading only 'content'
   reported 10,555 tokens while the request consumed 98,223):
   `check_token_accounting` — tokenized content+reasoning must account for
   usage.completion_tokens within 20%, else loud TOKEN_ACCOUNTING_MISMATCH
   exit 6 after persisting raw text. Fixture pins the exact incident numbers.
7. Consistency gate: qc_consistency.py (pure) + test_consistency.py.
   Calibration aborts the run unless prompt_tokens land within 32768 +/-3%.
   Verdict rests on sha256 of content and of reasoning_content compared
   separately; same-token-count-different-bytes MUST fail (fixture asserts the
   premise: completion token counts identical while hashes differ). Two red
   causes were mine and fixed at the root: an absolute-position ask window
   put a hard floor under prompt size and collapsed calibration to
   body_chars=64 -> window anchored to the sequence end instead.
8. Temperature forwarding: ONE builder, qc_common.build_chat_payload
   (temperature mandatory, key written unconditionally — a truthiness gate
   drops the legitimate 0.0; temperature=None raises; seed only when given,
   preserving prior wire behaviour). test_chat()'s inline payload left
   untouched so every existing script's bytes on the wire are unchanged.
   Regression covered three ways: unit, source inspection, and fake-server
   WIRE assertions (0.25/777 arrive; 0.0 survives; seed absent when
   unrequested) + a meta-test proving the assertions catch the old
   truthiness-drop bug.
9. run_all.py: additions are OPT-IN (--with-needles-v2 /
   --with-consistency); default STEPS, gate order and verdict semantics
   unchanged ({out_dir} placeholder added for artifact prefixes).
10. NOTES.md created: temperature=0 is greedy decoding, NOT deterministic
    inference; a determinism claim requires the engine's own deterministic
    switch + batch-size-1 exclusive lane + exact per-request seed; consistency
    verdicts must be quoted as "byte-exact repetition at temp-0 under the
    observed configuration" otherwise.
11. A tooling artifact corrupted three `api_key=args.api_key` call sites into
    `api_key=*** while editing (caught by py_compile, not by the rendered
    diff — grep/display were scrubbed too); repaired via byte-level string
    surgery and re-verified by compile + suite.
12. Verified: full suite `python3 -m unittest discover -s tests` = 52/52 OK
    (incl. the 9 pre-existing qc_table tests); py_compile clean on every
    touched module.

# Action log — arm timing, run ordering, grading contract, temperature probe (2026-12-17/18)

Requested (owner directive): (1) time every needle arm (pp + tg from a real
ttft, raw timers persisted alongside, keep --no-stream behind its flag);
(2) run the 32K consistency gate BEFORE the needle sets in run_all and report
its pp/tg the same way; (3) run the sets live with per-arm idle proof and
mean/spread; (4) commit de-sensitized. Mid-work owner correction + retraction:
recall/verdict from content ONLY (the verified-good grader at HEAD
test_needles_v2.py:448/:508 — content-only, reasoning for diagnostics);
fabricated split-count percentages were retracted and are NOT used anywhere;
new priority: a temperature-honoring probe (the engine silently ignores
fields — `model` included — so T may be ignored too); no artifact number may
be quoted without proving the artifact exists.

1. Followed the repo's ONE timing style rather than inventing one:
   qc_stream.stream_chat (its ttft/total/pp_tps/tg_tps, hardened against the
   2026-12-10 empty-read truncation) gained a `payload=` parameter so callers
   keep qc_common.build_chat_payload as the single body builder (temperature
   stays unconditional on the wire — the wire regression tests now cover the
   streamed path too). build_timing/timing_line live in qc_common next to the
   lane helpers; non-streaming arms keep pp/tg NULL (never faked from
   round-trip time).
2. test_needles_v2.py: streamed by default, --repeats N arms of one corpus
   (run_all's named sets pass 3), per-arm artifacts (.arm<i>), persisted
   timing block (ttft_s/total_s/decode_s/prompt_tokens/completion_tokens/
   reasoning_tokens/cached_tokens + pp_tps/tg_tps + lane_running before/after
   + timing_valid), printed pp/tg line beside the raw timers, per-set summary
   with numeric_summary mean/sd/min/max across arms. New exit codes:
   7 LANE_BUSY_TIMEOUT, 8 STREAM_STALL (partial text persisted first, N1-N5),
   9 GRADER_STREAM_MISMATCH.
3. Idle lane: qc_common.lane_running_requests parses
   tensorfold:num_requests_running from the engine /metrics (None = unknown,
   never 0); wait_lane_idle waits-and-rechecks (never kills anything) and the
   clients refuse to measure past --idle-timeout. An arm whose post-read shows
   a co-tenant is kept but marked timing_valid=false.
4. Grading contract, structurally enforced: grade() receives content only
   (docstring pins it); answer_omission_diagnostic parses content and
   reasoning SEPARATELY (found_in/answer_omission/recall_union, persisted but
   decision-inert) and the client aborts if grade().strict_recall ever
   disagrees with the independent content-only parse. Fixtures pin the
   behaviour with SYNTHETIC data only (reasoning-only answers never raise
   recall or flip a verdict; merged input would print 40/40 where the truth
   is 34/40).
5. test_consistency.py now streams per repeat (same timing block, same idle
   gate, --no-stream legacy kept), adds pp_tps_stats/tg_tps_stats to the
   result: the T=0 32K run is the cheap baseline the needle arms read against.
6. run_all.py: build_steps() pins the order — consistency (when enabled)
   runs after the cheap gates and BEFORE every needle set, legacy and v2;
   v2 steps pass --repeats 3 --timeout 7200 (an interrupted arm is worthless,
   so the harness clock must not be the thing that ends it).
7. test_temperature_probe.py: pinned prompt, no seed field, thinking on,
   3x per temperature across T=0.01/1.0 on the gated-idle lane; verdict is a
   collision test (any content+reasoning sha pair shared ACROSS temperatures
   => TEMPERATURE_IGNORED — a whole multi-K-token generation matching
   byte-for-byte across temperatures is not chance). Fake-endpoint fixtures
   prove both directions (temperature-blind responder => IGNORED;
   temperature-responsive => HONORED).
8. tests/fake_endpoint.py extended (no GPU needed for any of the above):
   real SSE bodies for stream=true (delay-before-write so ttft is real wire
   time), GET /metrics with a scriptable tensorfold:num_requests_running
   gauge (busy->idle transitions, missing-metrics path, co-tenant-appears
   path are all fixture-proven). New fixtures: 20 tests (timing, content-only
   grading, idle gate x4, repeats, ordering x3, probe x3, consistency timing
   x3); suite now 72/72 OK.
9. Tooling hazard recurred and was caught again: the display/edit pipeline
   scrubbed api_key=None / "Bearer " literals into *** in written files;
   repaired by byte-level surgery (grep -c '\*\*\*' over every touched file
   is part of the commit gate now, alongside the secret scan).
10. Live run on a TP=2 lane (ctx 524288) via a tunnel to the head's :8000 — probe first (priority), then consistency x3 T=0,
    then the two needle sets x3 arms T=1.0 thinking-on; per-arm idle proof
    before/after; results under results/live-* (gitignored). Findings are
    reported to the owner, not asserted here.

# Action log — temperature-probe validity gate + budget-floor preflight (2026-12-18)

Two instrument bugs, both proven against tests/fake_endpoint.py first, then
the corrected probe leg run against the live lane.

1. VALIDITY GATE (test_temperature_probe.py): the old gate required non-empty
   content. A thinking model with a modest budget legitimately spends ALL of it
   on reasoning (live 2026-12-17: six shots, finish=length, 0 content chars,
   ~28k reasoning chars each, all distinct) — the six shots were marked
   invalid and the probe printed INVALID_NOT_ENOUGH_TEMPS despite the data
   plainly supporting a verdict. Validity now rests on a USABLE GENERATED
   STREAM: content OR reasoning_content non-empty; the discrimination signal
   stays the (content_sha256, reasoning_sha256) pair. Zero bytes on BOTH
   streams everywhere is its own louder verdict, INVALID_NO_STREAM. Every
   verdict reason names the gate that fired (gate=NO_STREAM / gate=VALIDITY /
   gate=COLLISION / gate=ZERO_COLLISIONS), and the result now carries a
   per-temperature-PAIR verdict breakdown plus distinct-stream counts.
2. BUDGET FLOORS (standing owner rules, now enforced in code):
   * qc_common.PROBE_MIN_MAX_TOKENS=32768 + require_probe_budget(): probe-class
     requests (temperature probe, consistency probe) refuse to send anything
     below 32768 output tokens. qc_consistency.MIN_MAX_TOKENS aliases it
     (single source of truth); defaults and run_all's consistency step moved
     4096/8192 -> 32768.
   * test_needles_v2.preflight_guard(): named-instrument verdicts BEFORE any
     send — PRECHECK_CALIBRATION_DRIFT (codeword pinned at
     prompt_tokens=264,687, >1% off => abort: measuring a different prompt
     than every prior arm is not comparable), PRECHECK_BUDGET_FLOOR (pinned
     known-good completion budget ~258,607; generic floor 32768 for every run
     incl. ad-hoc corpora), PRECHECK_CTX_FIT (prompt+budget vs served ctx).
     Exit 10. --allow-calibration-drift is the explicit diagnostic escape and
     never bypasses the generic floors. run_all's codeword step now passes
     --per-line-allow 128 so the arm gets the known-good room (2048x40 gave
     81,920 and thinking ate it all).
3. Fixtures: +16 (now 88/88). Fake-endpoint proofs: reasoning-only shots =>
   HONORED end-to-end; zero-stream everywhere => INVALID_NO_STREAM + exit 2 +
   loud banner; gate-name in every printed reason; --max-tokens 8192 refused
   for BOTH probes with zero wire traffic; codeword drifted prompt => exit 10
   with PRECHECK_CALIBRATION_DRIFT and ZERO chat requests; drift-ack proceeds
   with a loud NOT-qualification-comparable WARN; common-word stays unpinned;
   --seed pinned-across-sends and omitted-by-default both proven on the wire.


## 2026-12-28 — needle key guard: two common words + unique key

Owner ruling: single common-English-word needle keys are invalid (they recur in
the story prose -> unattributable "incorrect hits"). Every needle key is now
`<common_a>-<common_b>-<key>` (two common words + globally unique nonce key).

* corpus-gen: generate() emits only two-word+key needles (kind `two-word-key`),
  unique pairs, unique key tokens, same seeded permutation/interference design;
  stats/to_json/help updated; `prove` adds key_three_parts, key_tokens_unique,
  keys_once_in_document (raw key occurrence == 1 in the prompt document).
* corpora/corpus-2048-common-key-s42.json: regenerated n=2048 seed 42,
  sha256 925dff1af8cccfd7c3788ec41ebddeacb170ae38d9d170431a84951a16c135e6;
  NAMED_TESTS["common-word-needle-retrieval"] points at it.
* needle_guard.py: deterministic pre-send guard — (1) keys unique in needle
  list, no containment; (2) EVERY corpus needle extracted from the prompt text
  (archive sentence form), exact values, exactly n, no missing/extra/dups;
  (3) every key occurs exactly once as a whole token in the prompt. CLI
  `--corpus FILE --document FILE [--list-needles] [--json]`.
* test_needles_v2.py runs needle_guard.guard() after building the prompt and
  REFUSES (exit 10, no request sent) on any failure; prints `NEEDLE-GUARD: ...`.
* tests/test_needle_guard.py: clean PASS; missing-needle injection (prompt and
  corpus-list), duplicate-needle injection (prompt and list), prose collision,
  key containment, CLI exit codes, vendored triple-key corpus PASS.
* prove on new corpus + dumped prompt: all checks PASS,
  KEYS_ONCE_IN_DOCUMENT total_occurrences=2048 == n, VERDICT CORPUS_UNAMBIGUOUS.


## 2026-12-28 — corpus-gen ported from Rust to Python

The repo mixed Rust (corpus-gen, Relax JIT) with Python. Owner ruling: make it
all Python. `corpus-gen/` is now a single stdlib-only Python script
`corpus_gen.py` (generate + `prove`), with the same SplitMix64 PRNG, same
config defaults, and byte-identical JSON output: regenerating seeds 42 and
128 from the four public-domain books reproduced the vendored corpora's
pinned sha256 exactly (seed 42: 925dff1a…; seed 128: 07a55a7a…).
The Rust crate (Cargo.toml, Cargo.lock, src/) and its target/ build cache
are removed; `.gitignore` no longer needs the target entry. Tests moved to
`tests/test_corpus_gen.py` (15 tests, incl. prove clean/missing-needle cases).
`validate_needle_corpora.py` invokes `python3 corpus-gen/corpus_gen.py prove`
via `--corpus-gen-script`; corpus-gen/AGENTS.md updated for the Python flow.


## 2026-12-28 — needle key is a non-word code; two common words only

Owner ruling: the needle key must read as TWO common words plus a KEY, not
three words. The 2-syllable nonce pseudo-word key is replaced by a 6-character
non-word key code (leading lowercase letter + letters/digits, at least one
digit, e.g. `k7f2m9`). Needle word is `<common_a>-<common_b>-<keycode>`:
`authority-winter-ka8gb6`.

* corpus-gen rewritten key_code(); `--syllables` knob and the nonce syllable
  generator removed. The JSON schema keeps key_format `two-common-word+key`
  and kind `two-word-key`.
* All 8 keyed corpora regenerated from the same books/seeds at their current
  densities (s42 n=2048; ladder 1024/1536/2048/3072 plus the superseded
  n=2048 ladder copies); sha256 pins in test_needles_v2.py and
  tests/test_needles_v2_named.py updated.
* Reference excerpt haystack/index rebuilt (build_excerpt_index.py): quick
  32K prefix_end_byte=136932, 64K=273652; quick-needle-32k prompt rebuilt.
* qwen38-27b-qad validation receipts (ladder + quick) regenerated offline
  tokenize-free/quick and against live /tokenize for ladder: all 6 pass
  (128K=127965, 192K=191740, 256K=255784, 384K=383515 prompt tokens).
* Full unittest suite: 145/145 OK.


## 2026-12-28 — needle key = two common words + ANSWER VALUE

Owner ruling (correction): key is the answer value. Needle word is
`<common_a>-<common_b>-<value>` (e.g. `harbour-stone-35086`); no random
suffix or nonce token is generated. Candidate common-word pairs are filtered
for duplicates so every needle (pair + value) is unique.

* corpus-gen: key suffix = the 5-digit answer value; `_mint_key`/key-code
  generator removed; duplicate pairs still skipped via the pair set.
  prove check `key_tokens_unique` replaced by `key_is_answer_value`;
  `word_shape_ok` is now exactly two lowercase word parts + 5-digit value.
* All 8 keyed corpora regenerated (same seeds/densities); sha256 pins updated.
* Reference excerpt haystack/index rebuilt (32K prefix_end_byte=136956,
  64K=274274). qwen38-27b validation receipts regenerated: 6/6 PASS.
* Full unittest suite: 145/145 OK.


## 2026-12-28 — needle label leaks answer: drop -<number> suffix

Owner ruling: the `-<value>` suffix in the needle label leaks the answer to
the model. Needle label is now exactly TWO common words: `<common_a>-<common_b>`
(e.g. `authority-winter`); the unique 5-digit answer value stays only in the
JSON `value` field and the archive sentence number. Duplicate word pairs are
filtered out to guarantee uniqueness; no random key/number suffix.

* corpus-gen: label = `f"{a.word}-{b.word}"`; prove drops key_two_parts/
  key_is_answer_value -> key_two_parts, key_is_answer_value removed,
  word_shape = `^[a-z]+-[a-z]+$`; 12 prove checks.
* All 8 keyed corpora regenerated; sha pins + reference excerpt map rebuilt
  (32K prefix_end_byte=138417, 64K=277321).
* qwen38-27b validation receipts regenerated: 6/6 PASS.
* Full unittest suite: 145/145 OK.


## 2026-12-28 — seed-driven common-word list + seed in corpus filenames

Owner rulings: (1) the seed must regenerate the common-word list — repeatable
per seed, seemingly random when the seed changes; (2) the seed must appear in
the corpus filename for tracking; (3) seed 42 is banned (models default to 42
as their deterministic random number).

* corpus_gen.common_lexicon now shuffles the common-band vocabulary with the
  seed (Rng(seed ^ 0x5EED5EED)) before truncating to max_lexicon: same seed =>
  identical list/order, any seed change => different order/list. Default seed
  is 314159 (was 42). `--dump-lexicon FILE` writes the seeded word list.
* `seeded_out_path()` auto-appends `-s<seed>` to `--out` (idempotent) so every
  generated corpus filename carries its seed.
* Main corpus regenerated at seed 314159: corpus-2048-common-key-s314159.json
  (sha 80281064…9f21); ladder corpora renamed with seed:
  corpus-1024-common-key-128k-s128.json, corpus-1536-common-key-192k-s192.json,
  corpus-2048-common-key-256k-s256.json, corpus-3072-common-key-384k-s384.json;
  superseded 2048 ladder copies likewise carry -s<seed>.
* Pins, quick excerpt meta, reference haystack/index (32K prefix_end_byte=
  138739, 64K=277161) and qwen38-27b validation receipts regenerated (6/6
  PASS). Docs: AGENTS.md seed section, README named-test row.


## 2026-12-28 — quick excerpt corpora vendored in repo

Owner directive: the corpus must be part of the repo. The 32K/64K quick
excerpt subsets are now checked in as first-class corpus files:
`corpora/corpus-256-common-key-32k-s384.json` (256 needles, sha 3a9629fe…)
and `corpora/corpus-512-common-key-64k-s384.json` (512 needles, sha 834ce944…),
with sha256 pins in `test_needles_v2.py`. `validate_needle_corpora.py` verifies
and proves the vendored subset files directly (fast path), and the quick
validation receipts are regenerated (2/2 PASS). `.gitignore` no longer ignores
`corpus/` (the four Gutenberg source books stay tracked). Tests: 147/147 OK.

## 2026-12-29 — legacy needle contract + uniform placement

* Harness contract updated (owner directive): haystack sentence is `The secret codeword for <word> is the number <number>.`; grader matches `<word>: <number>` (legacy LINE_RE, content-only). The ask lists the same sentence.
* Needles now uniformly distributed across the context: `build_haystack` cuts story text into n equal character chunks and plants needle i (ordered by `pos`) at the start of chunk i; receipt requires max gap <= 2x expected 1/n gap and exposes `uniform` (true). Reference excerpt haystack/index rebuilt (32K prefix_end_byte=153973, 64K=308440).
* Tests: `tests/test_needles_v2_named.py` gains `TestAnswerContractAndUniformPlacement` (3 tests); guard/corpus-gen/fake-endpoint/timing fixtures updated to `word: value` contract.

## 2026-12-29 — best-per-context report table + miss-rate PNG

Owner reporting format: for each context length report only the best thinking-level result; discard the worst level; show Recall, Missed, Miss rate and Elapsed.

* `needle_report.py`: `best_arm_row()` picks the highest-recall level (first listed on a tie; None recall treated as -1), computes missed = expected − recall and miss rate = missed/expected; `format_best_table()` renders the exact markdown table used in reports.
* `test_needles_v2.py` effort-sweep levels now carry `elapsed_s`; end-of-sweep report prints the one-row best table. `run_needle_quick.py` and `run_needle_length_ladder.py` summaries print the same table for their rungs.
* `plot_missrate_context.py`: PNG plot of miss rate (%) over context length on a base-2 log x axis, one curve per reasoning level, empty-content arms at 100% with hollow markers; accepts single-arm result JSONs or effort-sweep JSONs. Title format `vendor/repo [quant] [ctx]`; corpus filenames are listed at the bottom of each panel. Current Qwen38/Qwen4 plots in `results/needle_missrate_*.png`.
* Full quick/ladder runs now emit `missrate.png` in their `--out-dir` automatically (`--plot-title` overrides the title). Tests: `tests/test_needle_report.py` (5) + `tests/test_plot_missrate_context.py` (5); full suite 156/156 OK.

## 2026-12-30 — 8K/16K quick needle corpora + plot axis

Owner directive: add 8K and 16K needle tests for tiny models; tiny models otherwise have nothing to pass; update plot script.

* `build_excerpt_index.py`: `QUICK_TARGETS` adds `8k:64` and `16k:128`; excerpt index rebuilt with `8k` (`prefix_end_byte=38012`) and `16k` (`prefix_end_byte=76682`) targets; reference haystack sha unchanged (`9d97d778…`).
* Vendored new excerpt subsets: `corpora/corpus-64-common-key-8k-s384.json` (64 needles, sha `39292f38…`) and `corpora/corpus-128-common-key-16k-s384.json` (128 needles, sha `4493c71e…`); hashes pinned in `test_needles_v2.QUICK_SUBSET_CORPORA`; registered as `quick-needle-8k` / `quick-needle-16k` (outside the main ladder).
* `validate_needle_corpora.py` offline validation: 8K/16K PASS needle guard + `CORPUS_UNAMBIGUOUS`; receipts in `corpora/validation/`.
* `test_needles_v2.py`: quick tests gained 8K/16K; new `completion_budget()` applies the 32768 thinking-answer floor to very short tests (64 × 128 = 8192 → 32768; 128 × 128 = 16384 → 32768), ctx-capped, preventing `PRECHECK_BUDGET_FLOOR` refusal.
* `run_needle_quick.py`: default lengths now `8k,16k,32k,64k`; docs/validation/AGENTS updated.
* `plot_missrate_context.py`: x-axis fixed **8K–384K** (ticks 8K,16K,32K,64K,128K,192K,256K,384K); `CTX_RE` and `N_EXPECT` include 8K/16K; missing points remain NA at 100%. Existing plots regenerated with `*_axis8-384.png` names (new filenames avoid client cache).
* Tests: 165/165 OK (`python3 -m unittest discover tests -q`).

## 2026-12-30 — needle harness: no requester-side output token limit

Owner directive: the script must not set an output token limit; let the model
decide the upper limit; requester-side limits caused false failures.

* `qc_common.build_chat_payload(max_tokens=None)` omits `max_tokens` entirely.
* `test_needles_v2.run_arm()` sends `max_tokens=None` (no cap) for needle arms
  and the 32K pretest arms; `--max-tokens` option removed. `--per-line-allow`
  kept as a deprecated no-op so existing runners/commands still parse.
* `preflight_guard()` keeps calibration-drift and prompt ctx-fit (`prompt +
  out_margin <= ctx`) gates; removed the output-budget floor and
  `PRECHECK_BUDGET_FLOOR`. `CALIBRATION_PINS` no longer pins a completion
  budget. `finish=length` now reports "engine context limit (no requester
  max_tokens cap)".
* Tests updated (preflight, payload wire: `max_tokens` absent; full suite
  166/166 OK).

## 2026-12-30 — plot provenance: engine + serving host metadata

Owner directive: add engine name, source, release commit hash; serving machine
GPU type, VRAM size, driver version, CUDA/ROCm/oneAPI version.

* `plot_missrate_context.py`: every panel draws two provenance lines under the
  title — `Engine: … · source: … · release commit: …` and `Serving: GPU ·
  VRAM · driver · CUDA/ROCm/oneAPI`. Missing fields render explicitly as
  `not recorded`.
* Inputs: CLI flags `--engine-name/--engine-source/--engine-commit/--gpu-type/
  --vram/--driver/--cuda/--rocm/--oneapi`, `--meta-json`, or a
  `results_dir/meta.json` sidecar; `plot_results_dir(..., meta=...)` and
  `render_png(..., meta=...)` accept the dict directly.
* Existing plots regenerated as `results/needle_missrate_*_axis8-384-trace.png`
  with verified metadata: vLLM `0.36.0rc1.dev715` commit `478fca96c` (source
  `github.com/vllm-project/vllm`) on GB10 100805 MiB unified / driver 620.73.04
  / CUDA 13.0 (UMD 13.5); FLARE `0.7.11` commit `bf94837e48ac` (source
  `github.com/NVIDIA/hyperflare-inference`) on RTX PRO 6000 Blackwell Max-Q
  97887 MiB / driver 620.73.04 / CUDA 13.5.
* Tests: `tests/test_plot_missrate_context.py` provenance/sidecar tests; full
  suite 166/166 OK.

## 2026-12-30 — ladder runner includes 8K/16K quick rungs by default

Owner directive: add 8K/16K context lengths to the needle test so the output
plot is clean over the 8K–384K axis.

* `run_needle_length_ladder.py`: `build_rung_map()` merges quick excerpt rungs
  (`quick-needle-8k/16k/32k/64k`, exact 64/128/256/512 needles, no calibration
  pin) with calibrated ladder rungs (`128k/192k/256k/384k`).
* Default `--lengths` is now `8k,16k,32k,64k,128k,192k,256k,384k`: one run
  emits every point on the 8K–384K plot axis. Quick rungs skip the 32K pretest
  ramp; `--lengths` selection still accepts any subset.
* `run_needle_quick.py` already defaults to `8k,16k,32k,64k`; quick corpora,
  validation receipts, and `plot_missrate_context` axis 8K–384K were added in
  `c62c6dc`.
* Tests: `tests/test_needle_runners.py` (2).

## 2026-12-30 — quick descent 32K->16K->8K and 0.1% missing pass tolerance

Owner directives:

* Quick needle run starts at 32K only. If 32K fails, drop to 16K; if 16K fails,
  drop to 8K; stop at the first PASS. Do not run lower rungs after a PASS and
  do not run 64K or the 128K-384K ladder for a quick check.
  - `run_needle_quick.py`: default `--lengths` is now `32k,16k,8k`; stops on
    first PASS by default (`--no-stop-on-success` runs all selected); result is
    PASS if any rung passes (`quick_outcome`, exit 0), FAIL if none (1),
    INSTRUMENT if no usable result (2). Quick JSON records descent order,
    passed/failed labels, verdict.
* Pass criterion relaxed: allow at most 0.1% missing/wrong needles
  (`missed * 1000 <= n_expected`), with zero fabricated and zero duplicates.
  `wrong_value` counts as a miss. Grade JSON adds `missed`, `miss_rate`,
  `miss_tolerance_frac` (0.001).
  - Allowed misses by corpus: 64-512 -> 0; 1024-1536 -> 1; 2048 -> 2; 3072 -> 3.
* Tests: `tests/test_needle_runners.py` (5 total), `test_needles_v2_named.py`
  boundary test (1/1000 pass, 2/1000 fail, fabricated/duplicate fail).

## 2026-12-30 — pass tolerance update to 0.25% missing

Owner directive supersedes the 0.1% value: allow **<=0.25%** missing/wrong
needles (`missed * 400 <= n_expected`), zero fabricated, zero duplicates.

* `test_needles_v2.py`: `MISS_TOLERANCE_FRAC = 0.0025`; boundary test uses
  n=1000 (2 missed PASS, 3 missed FAIL) and exact n=400 (1 missed PASS,
  2 missed FAIL). Grade JSON `miss_tolerance_frac` now 0.0025.
* Allowed misses: 64/128/256 -> 0; 512 -> 1; 1024 -> 2; 1536 -> 3; 2048 -> 5;
  3072 -> 7. README table and criterion paragraph updated.

## 2026-12-30 — needle qualification plot = 8K–384K miss-rate ladder (owner directive)

Owner directive: the needle test's output plot must be the **8K to 384K miss-rate vs
context** curve (`missrate.png` from `run_needle_length_ladder.py` via
`plot_missrate_context.py`), not the four-panel `plot_needles_v2.py` figure.

* `run_needle_length_ladder.py` (default lengths 8k,16k,32k,64k,128k,192k,256k,384k)
  is THE qualification needle run: it writes `<out-dir>/missrate.png`, `ladder.json`,
  and per-rung JSON + log. Quick rungs (8K–64K) skip the pretest ramp; calibrated rungs
  (128K–384K) keep it.
* (`plot_needles_v2.py` was removed later the same day — see the REMOVED entry below.)
* Fleet battery scripts (hyperflare-fleet/scripts/battery_*.sh) now invoke
  `run_needle_length_ladder.py` for the needle phase and deliver `ladder/missrate.png`.

## 2026-12-30 — plot_needles_v2.py REMOVED (owner directive)

Owner directive: remove the 4-panel needle plot from the suite. `plot_needles_v2.py`
is deleted; its four-panel figure is no longer produced by any suite tool. The
needle plot is `missrate.png` (8K–384K miss rate vs context) written by
`run_needle_length_ladder.py` via `plot_missrate_context.py`.

## 2026-12-30 — ladder plot replot without rerunning (owner directive)

Owner directive: plots must regenerate without rerunning the needle test.
`run_needle_length_ladder.py --replot --out-dir <ladder-dir> [--plot-title T]` re-renders
`<ladder-dir>/missrate.png` from the saved rung JSONs (reads `ladder.json` for model/title);
it makes NO engine requests. Fleet helper: `hyperflare-fleet/scripts/replot_ladder.sh`.

## 2026-12-30 — needle qualification = FULL ladder, never 384K-only

Owner directive after a glm53f replot showed 64K–256K NA: a single rung (384K-only)
is not a qualification run. Always invoke the full ladder `run_needle_length_ladder.py`
(default 8k..384k; qwen4 256K ctx caps at 8k..256k). README states the rule.

## 2026-12-30 — missrate plot footer reports pp and tg speed (owner directive)

`plot_missrate_context.py` now collects arm timings from the saved rung JSONs and prints a
footer line: `Speed pp/tg (t/s, cold-prefill arm at each rung): 8K ... · 384K ...`
Per context it picks the cold-prefill arm (cached_tokens <= 2 or <5% of prompt) with the
highest uncached pp (`pp_tps_uncached`, fallback `pp_tps`) and reports that arm's pp and
`tg_tps`. If every arm reused a cached prefix it falls back to the highest uncached pp.
Existing plots regenerate from saved JSONs via `run_needle_length_ladder.py --replot` —
no rerun needed. Tests: `tests/test_plot_missrate_context.py::test_collect_speed_*`.


## 2026-12-31 — plot: continuous curves through NA rungs

- `plot_missrate_context.py`: effort lines now span the full 8K-384K axis and connect through missing
  rungs (NA, plotted at 100% hollow) instead of stopping at the last real point. Footnote updated:
  "NA = no result at 100% (curve connects through NA)". Regenerated: glm53f partial ladder-replot
  (64K-256K NA), qwen4 bf16 as-is (8K/16K NA), glm53f interim 7/8.


## 2026-12-31 — combined gx10 needle overview (4 models / 5 plots)

- `plot_missrate_context.py`: `render_png(..., cols=N)` grid layout (2-col x 3-row for 5 panels); existing single-row
  behavior unchanged when cols is omitted.
- New figure `needle-results/2026-12-30-gx10-needle-all-models/gx10_needle_all_models_5_plots.png`: ds41f, qwen38fn,
  qwen4 QAD, qwen4 bf16, glm53f (interim: 384K high measured 0.03 %, max arm in flight -> NA).

## 2026-12-31 — NA distinction: run-without-result vs not-run (owner directive)

- `plot_missrate_context.py`: removed synthetic NA-at-100% points for rungs with no data.
  A run that executed but has no scored result (`EMPTY_CONTENT`/unscored arm, or a ladder run
  recorded without a result JSON) is classified as a **100% miss** sample — hollow point at 100%,
  connected to its curve. A rung that did not run is **not run** and its data point is omitted;
  the fixed 8K–384K axis ticks remain. Legend/footer updated (`PLOT_NOTE`).
- `collect_series()` now consumes `ladder.json` run records to inject 100% miss for INSTRUMENT /
  no-result runs; `series_points()` gives the measured-only points used by the renderer.
- Tests: `tests/test_plot_missrate_context.py` 5 new tests (17 in file, full suite 179 OK),
  added after first observing them fail (TDD).
- Skill `needle-retrieval-testing` reference `references/missrate-reporting-plot.md` updated with
  the owner ruling. README plot section updated.
