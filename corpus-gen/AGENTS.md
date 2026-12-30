# corpus-gen — needle corpus for the long-context verbatim gate

Deterministic generator for the needle corpus consumed by `../test_needles_v2.py` (the only
needle harness). The soundness guard that runs before any prompt is sent lives at
`../needle_guard.py` (tests in `../tests/test_needle_guard.py`).

## Why this package exists

The legacy generator (`test_needles.py::gen_needles`) built codewords from index arithmetic
(`base[i%39]-tag(i/39)-suff[i%5]`) and embedded item `i` at a position monotonic in `i`, so each
"family" was a contiguous block of the document (measured 2026-12-16 on a serving lane:
family 'a' = 39 items in ranks 0.000..0.019). Every observed failure clustered inside exactly one
family — precisely what a *localised* KV/cache defect looks like when families are contiguous.
The test could not separate a spatial defect from a family artefact. Separately, the `word: 12345`
grammar matched the model's reasoning prose (`numbers: 93810`, `Archive: 44438`), manufacturing
false "fabricated codeword" counts.

## Corpus rules (owner directives, 2026-12-16 + 2026-12-28)

* **Every needle key is exactly TWO COMMON English words:** `<common_a>-<common_b>`
  (e.g. `although-pointed`). The answer value is separate JSON data, never a suffix. Single
  common-word keys are BANNED: a common word recurs in the story prose, so a "hit" cannot be
  attributed to the archive entry (incorrect hits).
* Needles are generated from common-word pairs; duplicate pairs are filtered out (never hidden
  behind a random suffix). The two common words are distinct; the pair is unique; the 5-digit
  answer value is unique.
* **Commonness is measured against the filler books themselves**: a word must occur at least
  `min_word_hits` times (ordinary) and at most `max_word_hits` times (not a stopword, not buried in
  hundreds of distractors). Proper nouns are excluded (lowercase surface >= capitalized surface).
* Interference is **declared and counted**: sibling triples share their first common word
  (`harbour-stone-<key1>`, `harbour-cedar-<key2>`, `harbour-ridge-<key3>`) — controlled near-twins.
  Siblings are exempt from `min_dist`; isolated items are not.
* Placement is uniform across the context: the harness cuts the story text into n equal
  character chunks and plants needle i (ordered by `pos`) at the start of chunk i, so every
  needle gap is one chunk plus one needle line; the receipt requires max gap <= 2x the
  expected 1/n gap.
* Answer contract: haystack sentence `The secret codeword for <word> is the number <value>.`;
  grader matches `<word>: <value>`. Values are unique random 5-digit numbers.
* **Prompt uniqueness (enforced deterministically)**: every needle key occurs EXACTLY ONCE as a
  whole key token in the prompt document actually sent. Checked by
  `python3 corpus-gen/corpus_gen.py prove --corpus FILE --document FILE` (check `keys_once_in_document`) and by
  `needle_guard.py` inside the harness before any request is sent.

## Invariants (enforced by `python3 -m unittest discover -s tests` and `corpus_gen.py prove`)

1. Every key has exactly 2 hyphen parts (`<common>-<common>`) and `kind == "two-word-key"`; no single common-word keys.
2. Both parts are in the common lexicon (frequency band, not proper nouns) and differ.
3. All full keys unique; word pairs unique; answer value is separate and unique; no key is a
   substring of another; isolated pairs at Levenshtein >= `min_dist`.
4. `prove --corpus --document`: word shape, 2 parts, unique words/values, no
   containment, sentence non-swallow, and every key raw-occurs exactly once in the document.
5. Same seed => identical corpus; ranks form a bijection; `pos` falls inside its rank bucket.
6. Interference siblings share their first word, are never adjacent in the document, and the
   grouped class is spread across the archive.
7. Undersized lexicon or impossible distance constraint fails loudly — filters never silently relax.

## Seed and the common-word list

The seed drives BOTH the common-word list and the needle draws: `common_lexicon`
filters the common-band vocabulary, sorts it deterministically, then shuffles it
with the seed (and truncates to `--max-lexicon`). Same seed => identical list;
a new seed => a seemingly random order/list. **Never use 42 as a seed** (models
default to 42 as their deterministic random number). The seed must appear in
the corpus filename for tracking: the generator appends `-s<seed>` automatically
(e.g. `corpus-2048-common-key-s314159.json`). `--dump-lexicon FILE` writes the
seeded common-word list (one word per line) for audit.

## Run it

Python 3 standard library only — no third-party packages, no Rust toolchain:

```sh
cd ..   # repo root
python3 corpus-gen/corpus_gen.py \
    --books corpus/moby_dick.txt --books corpus/great_expectations.txt \
    --books corpus/pride_and_prejudice.txt --books corpus/sherlock_holmes.txt \
    --n 2048 --seed 314159 --out corpora/corpus-2048-common-key.json
# -> writes corpora/corpus-2048-common-key-s314159.json
```

Run the test suite:

```sh
python3 -m unittest discover -s tests
```

## Proof + guard workflow (before sending a needle test to a model)

```sh
cd ..   # repo root
# 1. build + dump the exact prompt document (engine-free)
python3 test_needles_v2.py --test common-word-needle-retrieval --model m --out-prefix /tmp/x \
    --dump-document /tmp/prompt.document --dry-run
# 2. deterministic prompt proof (all checks incl. keys_once_in_document)
python3 corpus-gen/corpus_gen.py prove --corpus corpora/corpus-2048-common-key-s314159.json \
    --document /tmp/prompt.document
# 3. needle guard (every needle retrieved from corpus+prompt; missing/duplicate captured)
python3 needle_guard.py --corpus corpora/corpus-2048-common-key-s314159.json --document /tmp/prompt.document
```

The harness runs `needle_guard.guard()` itself on the built prompt and refuses (exit 10, no request
sent) on any failure: duplicate keys, key containment, keys occurring != 1 time in the prompt,
or any corpus needle missing/extra in the deterministic extraction.

## Conventions

* Std-only Python (no third-party packages): must run on cluster nodes and inside the JIT with no network.
* Determinism requires sorted iteration wherever a dict is walked; never emit dict order.
* `sha256sum` the corpus file into the qualification record so arms are comparable.
* Quick excerpt subset corpora are vendored in `corpora/` (`corpus-64-common-key-8k-s384.json`,
  `corpus-128-common-key-16k-s384.json`, `corpus-256-common-key-32k-s384.json`,
  `corpus-512-common-key-64k-s384.json`) and referenced by the quick named tests; their sha256
  is pinned in `test_needles_v2.py` like the ladder corpora.
* Tuning knobs are explicit: `--min-word-hits`, `--max-word-hits`, `--max-lexicon`, `--interference-frac`,
  `--min-dist`. If a run fails, report the error and decide — do not weaken a filter.
