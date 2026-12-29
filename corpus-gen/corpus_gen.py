#!/usr/bin/env python3
"""Deterministic needle corpus generator for the long-context verbatim gate.

Stdlib-only Python port of the original corpus generator.  Subcommands:

  python3 corpus-gen/corpus_gen.py --books FILE ... --n N --seed S --out FILE
  python3 corpus-gen/corpus_gen.py prove --corpus FILE [--document FILE]

Every needle label is TWO COMMON English words: `<common_a>-<common_b>`
(e.g. `harbour-stone`).  The answer VALUE (unique 5-digit number) is the key
kept in the corpus JSON `value` field, never embedded in the label (a label
must not leak its answer).  Commonness is measured over the same
Gutenberg-stripped prose the harness puts in the haystack.  Duplicate word
pairs are filtered out, never hidden behind a random suffix.  Placement is a
seeded permutation, so document position is decorrelated from index and group.
"""
import argparse
import json
import os
import re
import sys
from collections import namedtuple

MASK64 = (1 << 64) - 1

PARA_MIN = 200


class Rng:
    """SplitMix64 -- std-only deterministic PRNG."""

    def __init__(self, seed):
        self.state = int(seed) & MASK64

    def next_u64(self):
        self.state = (self.state + 0x9E3779B97F4A7C15) & MASK64
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
        return (z ^ (z >> 31)) & MASK64

    def below(self, n):
        if n == 0:
            return 0
        return self.next_u64() % n

    def range(self, lo, hi):
        assert hi > lo
        return lo + self.next_u64() % (hi - lo)

    def unit(self):
        return (self.next_u64() >> 11) / float(1 << 53)


def lev(a, b):
    """Levenshtein distance, two-row."""
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    cur = [0] * (len(b) + 1)
    for i in range(1, len(a) + 1):
        cur[0] = i
        for j in range(1, len(b) + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev, cur = cur, prev
    return prev[len(b)]


class Lex:
    """One lexicon entry with surface-case statistics, so proper nouns can be excluded."""

    __slots__ = ("word", "lower", "cap")

    def __init__(self, word, lower=0, cap=0):
        self.word = word
        self.lower = lower
        self.cap = cap

    def total(self):
        return self.lower + self.cap


_ALPHA_SPLIT = re.compile(r"[^A-Za-z]+")


def lexicon_stats(text):
    """Count lowercase and capitalized surface occurrences of every alphabetic token."""
    m = {}
    for tok in _ALPHA_SPLIT.split(text):
        if not tok:
            continue
        key = tok.lower()
        e = m.get(key)
        if e is None:
            e = Lex(key, 0, 0)
            m[key] = e
        if tok[0].isupper():
            e.cap += 1
        else:
            e.lower += 1
    return m


def prepare_text(raw):
    """Replicate the harness's filler preparation: strip the Project Gutenberg header and footer,
    then keep only substantial paragraphs."""
    body = raw
    i = body.find("*** START OF")
    if i != -1:
        nl = body.find("\n", i)
        if nl != -1:
            body = body[nl + 1:]
    else:
        i = body.find("***START OF")
        if i != -1:
            nl = body.find("\n", i)
            if nl != -1:
                body = body[nl + 1:]
    i = body.find("*** END OF")
    if i != -1:
        body = body[:i]
    else:
        i = body.find("***END OF")
        if i != -1:
            body = body[:i]

    kept = []
    cur = ""
    lines = body.split("\n")
    for line in lines:
        if line.endswith("\r"):
            line = line[:-1]
        t = line.strip()
        if t == "":
            s = cur.replace("\n", " ")
            if len(s.strip().encode("utf-8")) >= PARA_MIN:
                kept.append(s)
            cur = ""
        else:
            if cur:
                cur += " "
            cur += t
    s = cur.replace("\n", " ")
    if len(s.strip().encode("utf-8")) >= PARA_MIN:
        kept.append(s)
    return " ".join(kept)


def common_lexicon(stats, cfg):
    """Keep only COMMON words: frequent enough to be ordinary, not a stopword, mostly lowercase,
    inside the length band.  The seed decides the word-list order (same seed => identical
    list, different seed => a seemingly random order) and, when the pool exceeds
    `max_lexicon`, the seeded shuffle also decides which words are kept."""
    v = []
    for l in stats.values():
        w = l.word
        if (cfg.min_len <= len(w) <= cfg.max_len
                and all("a" <= c <= "z" for c in w)
                and any(c in "aeiou" for c in w)
                and cfg.min_word_hits <= l.total() <= cfg.max_word_hits
                and l.lower >= l.cap):
            v.append(l)
    v.sort(key=lambda l: (-l.total(), l.word))
    rng = Rng(int(cfg.seed) ^ 0x5EED5EED)
    for i in range(len(v) - 1, 0, -1):
        j = rng.below(i + 1)
        v[i], v[j] = v[j], v[i]
    return v[:cfg.max_lexicon]


Needle = namedtuple(
    "Needle",
    "word value pos rank group seq kind hits_a hits_b",
)


class Config:
    def __init__(self, n=2048, seed=314159, interference_frac=0.10, group_size=3,
                 min_dist=3, min_len=5, max_len=10, min_word_hits=20,
                 max_word_hits=400, max_lexicon=6000):
        self.n = n
        self.seed = seed
        self.interference_frac = interference_frac
        self.group_size = group_size
        self.min_dist = min_dist
        self.min_len = min_len
        self.max_len = max_len
        self.min_word_hits = min_word_hits
        self.max_word_hits = max_word_hits
        self.max_lexicon = max_lexicon


class CorpusGenError(Exception):
    pass


class LexiconTooSmall(CorpusGenError):
    pass


class TooDense(CorpusGenError):
    pass


class GroupBuild(CorpusGenError):
    pass


class GroupSize(CorpusGenError):
    pass


def _conflicts(used, w):
    """True if w is contained in, or contains, any already-accepted needle."""
    return any(w in x or x in w for x in used)


def _unique_value(rng, seen):
    while True:
        v = rng.range(10000, 100000)
        if v not in seen:
            seen.add(v)
            return v


def generate(cfg, lex):
    """Generate the corpus.  All randomness comes from cfg.seed."""
    if cfg.group_size < 2:
        raise GroupSize("group_size must be >= 2")
    n = cfg.n
    frac = min(1.0, max(0.0, cfg.interference_frac))
    grouped_raw = int(n * frac)
    grouped = grouped_raw - (grouped_raw % cfg.group_size)
    need_groups = grouped // cfg.group_size

    if len(lex) < 2:
        raise LexiconTooSmall(
            f"common-word lexicon has {len(lex)} entries, 2 required; widen the "
            f"commonness band (currently min_word_hits={cfg.min_word_hits}, "
            f"max_word_hits={cfg.max_word_hits}), raise --max-lexicon, or add books")

    rng = Rng(cfg.seed)
    out = []
    used = set()        # full needle keys
    used_pairs = set()  # two-common-word prefixes (unique pairs)
    values = set()      # unique answer values (the -<value> key suffix)
    isolated = []

    # ---- declared interference: siblings share the first common word (stem).
    g = 0
    gattempts = 0
    while len(out) < grouped:
        gattempts += 1
        if gattempts > need_groups * 400 + 20000:
            raise GroupBuild(
                f"built fewer than {need_groups} interference groups after "
                f"{gattempts} attempts; the lexicon is too small for compound siblings")
        stem = lex[rng.below(len(lex))]
        sib = []
        picks = set()
        tries = 0
        while len(sib) < cfg.group_size and tries < 4000:
            tries += 1
            other = lex[rng.below(len(lex))]
            if other.word == stem.word or other.word in picks:
                continue
            pair = f"{stem.word}-{other.word}"
            if pair in used_pairs:
                continue
            value = _unique_value(rng, values)
            cand = pair
            if cand in used:
                continue
            picks.add(other.word)
            used_pairs.add(pair)
            sib.append((other, value, cand))
        if len(sib) < cfg.group_size:
            continue
        for other, value, cand in sib:
            seq = len(out)
            used.add(cand)
            out.append(Needle(word=cand, value=value, pos=0.0, rank=0,
                              group=g, seq=seq, kind="two-word-key",
                              hits_a=stem.total(), hits_b=other.total()))
        g += 1

    # ---- free items: every key is <common_a>-<common_b>-<unique_key>.
    attempts = 0
    budget = max(n * 4000, 500000)
    while len(out) < n:
        attempts += 1
        if attempts > budget:
            raise TooDense(
                f"could not mint {n} two-common-word+key needles (reached {len(out)}): "
                f"gave up after {attempts} draws at min_dist {cfg.min_dist}; "
                f"lower --min-dist or widen the commonness band")
        a = lex[rng.below(len(lex))]
        b = lex[rng.below(len(lex))]
        if a.word == b.word:
            continue
        pair = f"{a.word}-{b.word}"
        if pair in used_pairs:
            continue
        value = _unique_value(rng, values)
        cand = pair
        if cand in used or _conflicts(used, cand):
            continue
        if cfg.min_dist > 0 and any(lev(x, cand) < cfg.min_dist for x in isolated):
            continue
        seq = len(out)
        used.add(cand)
        used_pairs.add(pair)
        isolated.append(cand)
        out.append(Needle(word=cand, value=value, pos=0.0, rank=0,
                          group=None, seq=seq, kind="two-word-key",
                          hits_a=a.total(), hits_b=b.total()))

    # ---- DECORRELATE position from index and group: seeded permutation + jitter in bucket.
    perm = list(range(n))
    for i in range(n - 1, 0, -1):
        j = rng.below(i + 1)
        perm[i], perm[j] = perm[j], perm[i]
    seen_ranks = set()
    for idx, item in enumerate(out):
        r = perm[item.seq]
        assert r not in seen_ranks, "permutation must be a bijection"
        seen_ranks.add(r)
        out[idx] = item._replace(rank=r, pos=(r + rng.unit()) / float(n))
    return out


def answer_line(nd):
    return f"{nd.word} => {nd.value}"


def stats(needles):
    """(total, two-word-key items, grouped, unique_words, unique_values)."""
    total = len(needles)
    triple = sum(1 for x in needles if x.kind == "two-word-key")
    grouped = sum(1 for x in needles if x.group is not None)
    uw = len({x.word for x in needles})
    uv = len({x.value for x in needles})
    return total, triple, grouped, uw, uv


def to_json(cfg, lexicon_size, needles):
    frac_s = repr(cfg.interference_frac)
    parts = []
    parts.append("{\n")
    parts.append('  "generator": "corpus-gen",\n')
    parts.append('  "key_format": "two-common-word+key",\n')
    parts.append('  "params": {\n')
    parts.append(
        f'    "n": {cfg.n}, "seed": {cfg.seed}, "interference_frac": {frac_s},\n'
        f'    "group_size": {cfg.group_size}, "min_dist": {cfg.min_dist}, '
        f'"min_len": {cfg.min_len}, "max_len": {cfg.max_len},\n'
        f'    "min_word_hits": {cfg.min_word_hits}, "max_word_hits": {cfg.max_word_hits}, '
        f'"max_lexicon": {cfg.max_lexicon}, '
        f'"lexicon_size": {lexicon_size}\n'
        "  },\n"
    )
    parts.append('  "answer_format": "<word> => <value>",\n')
    parts.append('  "needles": [\n')
    for i, nd in enumerate(needles):
        grp = "null" if nd.group is None else str(nd.group)
        line = (
            f'    {{"word": "{nd.word}", "value": {nd.value}, "pos": {nd.pos:.6f}, '
            f'"rank": {nd.rank}, "seq": {nd.seq}, "group": {grp}, "kind": "{nd.kind}", '
            f'"hits_a": {nd.hits_a}, "hits_b": {nd.hits_b}}}'
        )
        parts.append(line + ("\n" if i + 1 == len(needles) else ",\n"))
    parts.append("  ]\n}\n")
    return "".join(parts)


# ---------------------------------------------------------------------------
# prove -- structural and regex ambiguity proof for a generated corpus.
# ---------------------------------------------------------------------------

SENT_PREFIX = "The archive entry for "
SENT_MID = " carries the number "
SENT_SUFFIX = "."


class Check:
    __slots__ = ("name", "pass_", "detail")

    def __init__(self, name, pass_, detail):
        self.name = name
        self.pass_ = pass_
        self.detail = detail


def _fmt_list(items):
    return "[" + ", ".join(f'"{x}"' for x in items) + "]"


def _fmt_pairs(items):
    return "[" + ", ".join(f'("{w}", "{v}")' for w, v in items) + "]"


def word_shape_ok(w):
    """<common_a>-<common_b>: exactly two lowercase alphabetic words."""
    parts = w.split("-")
    if len(parts) != 2:
        return False
    for part in parts:
        if not part or not all("a" <= c <= "z" for c in part):
            return False
    return True


def _digits_ok(v):
    return len(v) == 5 and all("0" <= c <= "9" for c in v)


def _sentence(w, v):
    return f"{SENT_PREFIX}{w}{SENT_MID}{v}{SENT_SUFFIX}"


def load_corpus_pairs(corpus):
    """Extract (word, value) pairs from the corpus JSON."""
    try:
        with open(corpus, encoding="utf-8") as f:
            text = f.read()
    except OSError as e:
        raise CorpusGenError(f"cannot read {corpus}: {e}")
    out = []
    rest = text
    while True:
        i = rest.find('"word": "')
        if i == -1:
            break
        after = rest[i + 9:]
        j = after.find('"')
        if j == -1:
            break
        w = after[:j]
        k = after[j:].find('"value": ')
        if k == -1:
            break
        vs = after[j + k + 9:]
        digits = []
        for c in vs:
            if "0" <= c <= "9":
                digits.append(c)
            else:
                break
        out.append((w, "".join(digits)))
        rest = after[j:]
    return out


def extract(hay):
    """Scan a document for the extraction pattern, returning every (word, value) it matches."""
    out = []
    rest = hay
    while True:
        i = rest.find(SENT_PREFIX)
        if i == -1:
            break
        after = rest[i + len(SENT_PREFIX):]
        k = after.find(SENT_MID)
        if k == -1:
            break
        w = after[:k]
        vs = after[k + len(SENT_MID):]
        digits = []
        for c in vs:
            if "0" <= c <= "9":
                digits.append(c)
            else:
                break
        d = "".join(digits)
        if len(d) == 5 and len(vs) > 5 and vs[5] == "." and word_shape_ok(w):
            out.append((w, d))
        rest = vs
    return out


def prove(corpus, document=None):
    """Run the prove checks.  Returns (exit_code, lines)."""
    try:
        pairs = load_corpus_pairs(corpus)
    except CorpusGenError as e:
        return 2, [f"ERROR: {e}"]
    n = len(pairs)
    checks = []

    def add(name, ok, detail):
        checks.append(Check(name, ok, detail))

    words = [w for w, _ in pairs]
    bad_shape = [w for w in words if not word_shape_ok(w)]
    add("word_shape", not bad_shape,
        f"WORD=^[a-z]+-[a-z]+$ violations={len(bad_shape)} "
        f"{_fmt_list(bad_shape[:4])}")

    bad_parts = [w for w in words if len(w.split("-")) != 2]
    add("key_two_parts", not bad_parts,
        f"names not <common>-<common>: {len(bad_parts)} {_fmt_list(bad_parts[:4])}")

    vals = [v for _, v in pairs]
    bad_val = [v for v in vals if not _digits_ok(v)]
    add("value_shape", not bad_val, f"values not [0-9]{{5}}: {len(bad_val)}")

    ws = set(words)
    vs = set(vals)
    add("keys_unique", len(ws) == n, f"{len(ws)}/{n} distinct words")
    add("values_unique", len(vs) == n, f"{len(vs)}/{n} distinct values")

    contained = []
    by_first = {}
    for w in words:
        if w:
            by_first.setdefault(w[0], []).append(w)
    for w in words:
        for bucket in by_first.values():
            for cand in bucket:
                if cand == w:
                    continue
                if cand in w:
                    contained.append(f"{w} contains {cand}")
    add("no_word_contains_another", not contained,
        f"violations={len(contained)} {_fmt_list(contained[:4])}")

    delim = [w for w in words if "=>" in w]
    add("no_delimiter_in_word", not delim, f"words containing '=>': {len(delim)}")

    swallow = []
    for i in range(len(pairs)):
        wi, vi = pairs[i]
        si = _sentence(wi, vi)
        for j in range(len(pairs)):
            if i == j:
                continue
            wj, vj = pairs[j]
            if _sentence(wj, vj) in si or f"{wj}{SENT_MID}" in si:
                swallow.append(f"S_{i} swallows {wj}")
            if wi == wj:
                swallow.append(f"duplicate key {wj}")
    add("sentences_not_swallowable", not swallow,
        f"violations={len(swallow)} {_fmt_list(swallow[:4])}")

    ask_example = "<word> => <number>"
    ex = extract(f"{SENT_PREFIX}harbour-stone{SENT_MID}12345{SENT_SUFFIX}")
    example_safe = "=> 1" not in ask_example and len(ex) == 1
    add("ask_example_disjoint", example_safe,
        f"literal '<word> => <number>' has no 5-digit right side; probe parse={len(ex)}")

    if document:
        try:
            with open(document, encoding="utf-8") as f:
                hay = f.read()
        except OSError as e:
            return 2, [f"ERROR: cannot read document {document}: {e}"]
        got = extract(hay)
        want = set(pairs)
        gotset = set(got)
        missing = list(want - gotset)
        extra = list(gotset - want)
        add("document_exact_extraction",
            len(got) == n and not missing and not extra,
            f"matches={len(got)} expected={n} missing={len(missing)} "
            f"extra={_fmt_pairs(extra[:4])} chars={len(hay)}")
        not_once = []
        total_occ = 0
        for w in words:
            cnt = hay.count(w)
            total_occ += cnt
            if cnt != 1:
                not_once.append(f"{w}={cnt}")
        add("keys_once_in_document", not not_once,
            f"total_occurrences={total_occ} expected={n} "
            f"violations={_fmt_list(not_once[:4])}")
        ask_hits = hay.count("carries the number")
        quoted = 1 if "Some entries state" in hay else 0
        add("no_pattern_outside_needles", ask_hits == n + quoted,
            f"'carries the number' occurrences={ask_hits} "
            f"(needles={n} + ask-quote={quoted})")
    else:
        add("document_exact_extraction", False, "skipped: pass --document")

    failed = sum(1 for chk in checks if not chk.pass_)
    lines = [f"corpus-gen prove: {n} needles from {corpus}"]
    for chk in checks:
        lines.append(f"   [{'PASS' if chk.pass_ else 'FAIL'}] {chk.name} -- {chk.detail}")
    if failed == 0:
        lines.append("VERDICT CORPUS_UNAMBIGUOUS")
        return 0, lines
    lines.append(f"VERDICT CORPUS_AMBIGUOUS checks_failed={failed}")
    return 1, lines


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def seeded_out_path(path, seed):
    """Corpus filenames carry the seed for tracking: insert `-s<seed>` before `.json`
    (or append it) unless the basename already ends with that seed suffix."""
    base = os.path.basename(path)
    suffix = f"-s{int(seed)}"
    if base.endswith(".json"):
        stem = base[:-5]
        if stem.endswith(suffix):
            return path
        return os.path.join(os.path.dirname(path), stem + suffix + ".json")
    if base.endswith(suffix):
        return path
    return os.path.join(os.path.dirname(path), base + suffix)


def _num(s, flag):
    try:
        return int(s)
    except ValueError:
        print(f"ERROR: bad {flag} value {s}: invalid integer", file=sys.stderr)
        sys.exit(2)


def _main_prove(argv):
    corpus = None
    doc = None
    k = 0
    while k < len(argv):
        if argv[k] == "--corpus" and k + 1 < len(argv):
            corpus = argv[k + 1]
        elif argv[k] == "--document" and k + 1 < len(argv):
            doc = argv[k + 1]
        k += 1
    if corpus is None:
        print("ERROR: prove needs --corpus FILE [--document FILE]", file=sys.stderr)
        sys.exit(2)
    rc, lines = prove(corpus, doc)
    if rc == 2:
        print(lines[0], file=sys.stderr)
        sys.exit(2)
    for line in lines:
        print(line)
    sys.exit(rc)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "prove":
        _main_prove(argv[1:])

    ap = argparse.ArgumentParser(
        prog="corpus-gen",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=(
            "corpus-gen --books FILE [--books FILE ...] --n N --seed S --out FILE\n"
            "Every needle label is TWO COMMON English words: <common_a>-<common_b>\n"
            "(e.g. harbour-stone); the unique 5-digit answer value is stored in the\n"
            "JSON value field and never embedded in the label.  Single common-word\n"
            "labels are banned (a common word recurs in the story prose ->\n"
            "unattributable hits).  Duplicate word pairs are filtered out; no random\n"
            "suffix is generated.  Commonness is measured against the same books that\n"
            "supply the filler prose.  See AGENTS.md."
        ),
    )
    defaults = Config()
    ap.add_argument("--n", type=int, default=defaults.n)
    ap.add_argument("--seed", type=int, default=defaults.seed)
    ap.add_argument("--interference-frac", type=float, default=defaults.interference_frac)
    ap.add_argument("--group-size", type=int, default=defaults.group_size)
    ap.add_argument("--min-dist", type=int, default=defaults.min_dist)
    ap.add_argument("--min-len", type=int, default=defaults.min_len)
    ap.add_argument("--max-len", type=int, default=defaults.max_len)
    ap.add_argument("--min-word-hits", type=int, default=defaults.min_word_hits)
    ap.add_argument("--max-word-hits", type=int, default=defaults.max_word_hits)
    ap.add_argument("--max-lexicon", type=int, default=defaults.max_lexicon)
    ap.add_argument("--books", action="append", default=[],
                    help="reference prose file (repeatable; at least one required)")
    ap.add_argument("--out", default=None,
                    help="write JSON here (default: stdout); -s<seed> is appended to the "
                         "filename automatically unless already present")
    ap.add_argument("--dump-lexicon", default=None,
                    help="write the seeded common-word list (one word per line) here")
    args = ap.parse_args(argv)

    if not args.books:
        print("ERROR: at least one --books FILE is required (the commonness reference text)",
              file=sys.stderr)
        sys.exit(2)

    cfg = Config(
        n=args.n, seed=args.seed, interference_frac=args.interference_frac,
        group_size=args.group_size, min_dist=args.min_dist, min_len=args.min_len,
        max_len=args.max_len, min_word_hits=args.min_word_hits,
        max_word_hits=args.max_word_hits, max_lexicon=args.max_lexicon,
    )

    merged = {}
    total_bytes = 0
    for b in args.books:
        try:
            with open(b, encoding="utf-8") as f:
                raw = f.read()
        except OSError as e:
            print(f"ERROR: cannot read book {b}: {e}", file=sys.stderr)
            sys.exit(1)
        text = prepare_text(raw)
        total_bytes += len(text.encode("utf-8"))
        for k, v in lexicon_stats(text).items():
            e = merged.get(k)
            if e is None:
                e = Lex(v.word, 0, 0)
                merged[k] = e
            e.lower += v.lower
            e.cap += v.cap

    lex = common_lexicon(merged, cfg)
    if not lex:
        print(
            f"ERROR: no words passed the commonness filter (min_word_hits={cfg.min_word_hits}, "
            f"max_word_hits={cfg.max_word_hits}, min_len={cfg.min_len}, max_len={cfg.max_len}); "
            f"widen the band", file=sys.stderr)
        sys.exit(1)

    try:
        needles = generate(cfg, lex)
    except CorpusGenError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)

    if args.dump_lexicon:
        try:
            with open(args.dump_lexicon, "w", encoding="utf-8") as f:
                f.write("\n".join(l.word for l in lex) + "\n")
        except OSError as e:
            print(f"ERROR: cannot write {args.dump_lexicon}: {e}", file=sys.stderr)
            sys.exit(1)
        print(f"  wrote lexicon list ({len(lex)} words, seed {cfg.seed}) to {args.dump_lexicon}")

    doc = to_json(cfg, len(lex), needles)
    out_path = seeded_out_path(args.out, cfg.seed) if args.out is not None else None
    if out_path is not None:
        try:
            with open(out_path, "w", encoding="utf-8") as f:
                f.write(doc)
        except OSError as e:
            print(f"ERROR: cannot write {out_path}: {e}", file=sys.stderr)
            sys.exit(1)
    else:
        sys.stdout.write(doc)

    total, triple, grouped, uw, uv = stats(needles)
    groups = max((x.group for x in needles if x.group is not None), default=-1) + 1
    hits = [min(x.hits_a, x.hits_b) for x in needles]
    min_hits = min(hits) if hits else 0
    max_hits = max(hits) if hits else 0
    print(
        f"corpus-gen: books={len(args.books)} ({total_bytes} B) lexicon={len(lex)} | "
        f"n={total} two-word-key={triple} grouped={grouped} groups={groups} "
        f"unique_words={uw} unique_values={uv}")
    print(
        f"  key format = <common_a>-<common_b> (value separate) | needle common-word frequency band "
        f"(min element): {min_hits}..{max_hits} occurrences")
    if out_path is not None:
        print(f"  wrote {out_path}")


if __name__ == "__main__":
    main()
