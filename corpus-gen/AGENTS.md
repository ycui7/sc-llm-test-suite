# corpus-gen — needle corpus for the long-context verbatim gate

Deterministic generator for the needle corpus consumed by `../test_needles.py`.

## Why this package exists

The legacy generator (`test_needles.py::gen_needles`) built codewords from index arithmetic
(`base[i%39]-tag(i/39)-suff[i%5]`) and embedded item `i` at a position monotonic in `i`. Measured on
the DeepSeek-V4.1-Flash lane, 2026-12-16:

```
family 'a': 39 items, document span 0.000..0.019   (contiguous)
family 'b': 39 items, document span 0.019..0.038   (contiguous)
→ 53 families, each one a solid block of the archive
```

Every observed failure clustered inside exactly **one** family — which is precisely what a *localised*
KV/cache defect looks like when families are contiguous. The test could not separate a spatial defect
from a family artefact. Separately, the `word: 12345` answer grammar matched the model's own reasoning
prose (`numbers: 93810`, `Archive: 44438`) and manufactured false "fabricated codeword" counts.

## Corpus rules (owner directives)

* **7/8 of needles are real English words**, randomly selected and unique — invented words are not
  acceptable (2026-12-16). They are drawn from the vocabulary of the filler books in `../corpus/`,
  filtered to rare words (`max_filler_hits`) so an archive entry is not confusable with incidental
  prose.
* **1/8 may be invented codewords** (pronounceable nonces), which test pure verbatim recall.
* Unique random 5-digit values, pinned seeds, per-needle exact-match grading, filler text is real
  prose (2026-10-05 spec) — unchanged.
* Placement is a seeded permutation, so document position is decorrelated from item index and from
  every interference group.
* Interference is **declared and counted**: real-word siblings share a `group_prefix`-length stem.
* Answer contract: `<word> => <value>` (delimiter cannot occur in prose).

## Invariants (enforced by `cargo test` / Relax)

1. `real == round(7/8 * n)`, `invented == n - real`, and every real word exists in the book vocabulary.
2. All words unique; all values unique 5-digit; isolated pairs at Levenshtein ≥ `min_dist`.
3. Same seed ⇒ identical corpus; ranks form a bijection and `pos` falls inside its rank bucket.
4. Groups do not clump by document rank and siblings are never adjacent (regression test for the
   legacy confound); siblings share the declared stem.
5. Words exceeding `max_filler_hits` are ineligible.
6. Answer lines require ` => `; the prose forms that broke the old grader cannot parse.
7. Undersized pools and impossible distance constraints fail loudly — never silently relax a filter.

## Run it (dev loop = Relax, per standing directive)

```sh
RELAX=/home/ycui/workspace/relax/target/release/relax
cd /home/ycui/workspace/sc-llm-test-suite/corpus-gen
$RELAX test corpus-gen
$RELAX run corpus-gen -- --books ../corpus/moby_dick.txt --books ../corpus/great_expectations.txt \
    --books ../corpus/pride_and_prejudice.txt --books ../corpus/sherlock_holmes.txt \
    --n 2048 --seed 42 --out /tmp/corpus-2048-real-s42.json
```

Ship with rustc, never with JIT artefacts:

```sh
export PATH=$HOME/.cargo/bin:$PATH
cargo test && cargo build --release
```

## Conventions

* Std-only, no crates.io dependencies: must run on cluster nodes and inside the JIT with no network.
* Determinism requires sorted iteration wherever a `HashMap` is walked (`by_prefix`, `english_pool`) —
  never emit HashMap order.
* Record `sha256sum` of the corpus file in the qualification record so arms are comparable.
* Do not silently lower `min_dist` or raise `max_filler_hits` to make a run succeed; report the error
  and decide. Accidental near-twins must not be confused with declared interference.
