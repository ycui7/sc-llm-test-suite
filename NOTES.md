# NOTES

Standing interpretive notes for the suite. Read these before quoting any
verdict as a fact about the model — they are about what the instruments can
and cannot claim.

## temperature=0 is greedy decoding, NOT deterministic inference

`test_consistency.py` (3x identical sends at temperature=0, PASS only on
byte-hash identity of content AND reasoning_content) measures **repeatability
under the current serving configuration**. It is not, and cannot be, proof of
"deterministic inference" on its own. The distinction matters because serving
stacks break byte-exactness for reasons that have nothing to do with the
sampling temperature:

* **Batching nondeterminism.** Kernels (matmul reductions, attention)
  accumulate in batch-dependent order; the same request batched with different
  neighbours produces different low-order bits, and at any temperature those
  bits can flip an argmax. A model lane shared with other traffic is therefore
  **not** a determinism testbed — a PASS on a shared lane is a lucky-or-shallow
  result, and a FAIL is not evidence of a broken engine.
* **Prefix/KV-cache state.** Cached vs recomputed prefill take different
  numerical paths; a warm-cache repeat and a cold-cache repeat are not the same
  computation. (See gate 5, `test_prefix_cache.py` — caching is ON by design on
  the fleet.)
* **CUDA/graph-level variance.** cudnn autotune, captured CUDA graphs, chunked
  prefill boundaries and engine version drift all move reduction order.
* **thinking models.** The reasoning stream is part of the output; comparing
  only `content` while `reasoning_content` diverges (or is silently dropped —
  the 10,555-vs-98,223 grader blind spot) is not a consistency measurement at
  all. That is why `test_consistency.py` hashes BOTH streams separately and
  why `test_needles_v2.py` refuses to score when the tokenized assistant text
  cannot account for `usage.completion_tokens` (>20% divergence = loud
  `TOKEN_ACCOUNTING_MISMATCH`, exit 6).

A **determinism claim** requires all of:

1. the engine's own deterministic switch (e.g. vLLM `--enforce-eager` +
   documented deterministic kernels / llama.cpp `--seed` with a fixed
   `-np`/batch composition) — the OpenAI-API `seed` field alone is
   insufficient, and engines have demonstrated they silently ignore fields
   they do not implement, so honoring it must be verified by probe, not
   assumed;
2. **batch-size 1 with an exclusive lane** — no other traffic on the GPU
   during the measurement (fleet rule: zero interference; solo phase), so the
   reduction order cannot depend on neighbours;
3. an **exact per-request seed** sent on every repeat (`test_consistency.py`
   sends `seed=42` by default; `--no-seed` demotes the verdict to "temperature-0
   agreement" and it must not be quoted as determinism), plus identical prompt
   bytes across repeats (the script pins the prompt by construction and records
   its sha256).

Absent (1) and (2), report `test_consistency.py` results as **"byte-exact
repetition at temperature=0 under the observed serving configuration"** — never
as "the model/engine is deterministic". Historical context: the runner once
never passed `temperature` and the client default of 1.0 silently governed
every "operating condition" claim; that class of silent-default bug is why the
suite now routes every request body through `qc_common.build_chat_payload`
(temperature written unconditionally; `None` rejected) and regression-tests
the wire bytes against a local fake endpoint (`tests/test_payload_forwarding.py`).

## Needle corpora are pinned by sha256, verified before the run

The named tests (`common-word-needle-retrieval`, `codeword-needle-retrieval`)
read the vendored files under `corpora/` and compare their sha256 against
`test_needles_v2.NAMED_TESTS` **before any engine call**; a mismatch aborts
(`FATAL: corpus sha256 mismatch`). Arms are only comparable if the corpus is
provably identical, so a corpus change is a deliberate re-vendor + registry
update, never an edit. Keep disabled registry entries commented with a
why-note rather than deleting them.

## Grades must be provable from persisted raw text

The N1-N5 arms stored only grades; when the verdict was later questioned, the
raw assistant text was gone and the claim became unprovable. Every v2 needle
run writes `<out-prefix>.answer.txt` (content), `<out-prefix>.reasoning.txt`
(reasoning_content, written even when empty so absent≠empty) and
`<out-prefix>.raw.json` (full response) *before* any check may refuse to
score. If you cannot reproduce the grade from those artifacts, the grade does
not exist.
