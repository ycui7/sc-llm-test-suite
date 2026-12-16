# corpus-gen — needle corpus for the long-context verbatim gate

Deterministic generator for the needle corpus consumed by `../test_needles.py`.

## Why this package exists

The legacy generator (`test_needles.py::gen_needles`) built codewords from index arithmetic
(`base[i%39]-tag(i/39)-suff[i%5]`) and embedded item `i` at a position monotonic in `i`. Measured on
the DeepSeek-V4.1-Flash lane, 2026-12-16:

```
family 'a': 39 items, document span 0.000..0.019   (contiguous)
family 'b': 39 items, document span 0.019..0.038   (contiguous)
→ 53 families, each a solid block of the archive
```

Every failure clustered inside exactly **one** family — precisely what a *localised* KV/cache defect
looks like when families are contiguous. The test could not separate a spatial defect from a family
artefact. Separately, the `word: 12345` grammar matched the model's reasoning prose (`numbers:
93810`, `Archive: 44438`) and manufactured false "fabricated codeword" counts.

## Corpus rules (owner directives, 2026-12-16)

* **7/8 of needles are real English; 1/8 may be invented codewords.**
* Real needles are **common English words**, or **two-word combinations** of common words — never rare
  book words. Commonness is measured against the filler books themselves: a word must occur at least
  `min_word_hits` times (ordinary) and at most `max_word_hits` times (not a stopword, and not so
  frequent that the archive buries the needle in distractors).
* **Proper nouns are excluded**: a candidate survives only if its lowercase surface form occurs at
  least as often as its capitalized form.
* Interference is **declared and counted**, and is always a compound family whose siblings share their
  first word (`harbour-stone`, `harbour-cedar`, `harbour-ridge`) — controlled near-twins built only
  from common words. Interference siblings are deliberately confusable, so they are exempt from
  `min_dist`; isolated items are not, so accidental twins cannot be mistaken for declared interference.
* Placement is a seeded permutation, so document position is decorrelated from item index and from
  group.
* Answer contract: `<word> => <value>` — the delimiter cannot occur in prose.
* Inherited from the 2026-10-05 spec: real prose filler, unique random 5-digit values, per-needle
  exact-match grading, pinned seeds.

## Invariants (enforced by `cargo test` / Relax)

1. `real == round(7/8·n)`, `invented == n − real`; both single words and compounds occur.
2. Every real element is in the common lexicon, inside the frequency band, and not a proper noun.
3. All words unique; all values unique 5-digit; isolated pairs at Levenshtein ≥ `min_dist`.
4. Same seed ⇒ identical corpus; ranks form a bijection; `pos` falls inside its rank bucket.
5. Interference siblings share their first word, are never adjacent in the document, and the grouped
   class is spread across the archive like everything else (regression test for the legacy confound).
6. Stopword-frequency and rare words are rejected by the band; an undersized lexicon or an impossible
   distance constraint fails loudly — filters are never silently relaxed.

## Run it (dev loop = Relax, per standing directive)

```sh
RELAX=/home/ycui/workspace/relax/target/release/relax
cd /home/ycui/workspace/sc-llm-test-suite/corpus-gen
$RELAX test corpus-gen
$RELAX run corpus-gen -- --books ../corpus/moby_dick.txt --books ../corpus/great_expectations.txt \
    --books ../corpus/pride_and_prejudice.txt --books ../corpus/sherlock_holmes.txt \
    --n 2048 --seed 42 --out /tmp/corpus-2048-common-s42.json
```

Ship with rustc, never with JIT artefacts:

```sh
export PATH=$HOME/.cargo/bin:$PATH
cargo test && cargo build --release
```

## Conventions

* Std-only, no crates.io dependencies: must run on cluster nodes and inside the JIT with no network.
* Determinism requires sorted iteration wherever a `HashMap` is walked; never emit HashMap order.
* `sha256sum` the corpus file into the qualification record so arms are comparable.
* Tuning knobs are explicit: `--min-word-hits`, `--max-word-hits`, `--max-lexicon`, `--compound-frac`,
  `--interference-frac`, `--min-dist`. If a run fails, report the error and decide — do not weaken a
  filter to make it pass.
