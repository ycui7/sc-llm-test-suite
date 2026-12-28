//! Needle corpus for the long-context verbatim-recall gate.
//!
//! Two problems with the legacy generator (`test_needles.py::gen_needles`) motivated this package.
//!
//! 1. STRUCTURE. It built codewords from index arithmetic (`base[i%39]-tag(i/39)-suff[i%5]`) and
//!    embedded item `i` at a position monotonic in `i`, so each "family" was a contiguous block of the
//!    document (measured 2026-12-16 on the DS4.1-Flash lane: family 'a' = 39 items in ranks
//!    0.000..0.019). Every observed failure clustered inside exactly one family -- which is exactly
//!    what a LOCALISED KV/cache defect looks like when families are contiguous. The test could not
//!    distinguish a spatial defect from a family artefact.
//!
//! 2. GRAMMAR. The `word: 12345` answer pattern matched the model's own reasoning prose
//!    (`numbers: 93810`, `Archive: 44438`), manufacturing "fabricated codeword" counts that were
//!    grader artefacts.
//!
//! Corpus rules (owner directives, 2026-12-16 + 2026-12-28):
//!   * every needle key is TWO COMMON English words plus a unique KEY token
//!     (`<common_a>-<common_b>-<key>`); single common-word keys are banned because a common word
//!     recurs in the story prose and any "hit" would be unattributable (incorrect hits);
//!   * the key token is globally unique across the corpus, so every needle key is unique in the
//!     needle list AND occurs exactly once in the prompt document (checked by `prove --document`);
//!   * "common" is measured from the filler books themselves: a word must occur at least
//!     `min_word_hits` times (so it is ordinary) and at most `max_word_hits` times (so it is not a
//!     stopword, and so the archive does not bury the needle in 900 distractors);
//!   * proper nouns are excluded: a word is kept only when its lowercase surface form occurs at least
//!     as often as its capitalized form (`ahab` is rejected, `harbour` is kept);
//!   * placement is a seeded permutation, decorrelating document position from index and group;
//!   * interference is DECLARED and counted, and is built from compounds whose siblings share their
//!     first word (`harbour-stone`, `harbour-cedar`, `harbour-ridge`) -- controlled near-twins made
//!     only of common words;
//!   * answer contract is `<word> => <value>`; the delimiter cannot occur in prose.
//!
//! Inherited from the 2026-10-05 spec: filler is real prose from `corpus/`, unique random 5-digit
//! values, per-needle exact-match grading, pinned seeds.

use std::collections::{HashMap, HashSet};

/// SplitMix64 -- std-only deterministic PRNG.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed)
    }
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }
    pub fn below(&mut self, n: usize) -> usize {
        if n == 0 {
            return 0;
        }
        (self.next_u64() % n as u64) as usize
    }
    pub fn range(&mut self, lo: u32, hi: u32) -> u32 {
        debug_assert!(hi > lo);
        lo + (self.next_u64() % (hi - lo) as u64) as u32
    }
    pub fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
}

const ONSETS: [&str; 17] = [
    "br", "kl", "dr", "fr", "gl", "mr", "pl", "scr", "th", "vex", "zeph", "qu", "nub", "sk", "tw",
    "wald", "xo",
];
const NUCLEI: [&str; 8] = ["a", "e", "i", "o", "u", "ae", "ei", "ou"];
const CODAS: [&str; 12] = [
    "nd", "rk", "lt", "st", "mp", "rt", "sk", "th", "lk", "rn", "sh", "pt",
];

/// One pronounceable nonce -- the unique KEY token appended to every needle key.
pub fn nonce(rng: &mut Rng, syllables: usize) -> String {
    let mut s = String::new();
    for _ in 0..syllables.max(1) {
        s.push_str(ONSETS[rng.below(ONSETS.len())]);
        s.push_str(NUCLEI[rng.below(NUCLEI.len())]);
        s.push_str(CODAS[rng.below(CODAS.len())]);
    }
    s
}

/// Levenshtein distance, two-row.
pub fn lev(a: &str, b: &str) -> usize {
    let ab: Vec<char> = a.chars().collect();
    let bb: Vec<char> = b.chars().collect();
    if ab.is_empty() {
        return bb.len();
    }
    if bb.is_empty() {
        return ab.len();
    }
    let mut prev: Vec<usize> = (0..=bb.len()).collect();
    let mut cur = vec![0usize; bb.len() + 1];
    for i in 1..=ab.len() {
        cur[0] = i;
        for j in 1..=bb.len() {
            let cost = if ab[i - 1] == bb[j - 1] { 0 } else { 1 };
            cur[j] = (prev[j] + 1).min(cur[j - 1] + 1).min(prev[j - 1] + cost);
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    prev[bb.len()]
}

/// One lexicon entry with surface-case statistics, so proper nouns can be excluded.
#[derive(Debug, Clone)]
pub struct Lex {
    pub word: String,
    /// Times it appeared lowercase (or all-lowercase within a sentence).
    pub lower: usize,
    /// Times it appeared with a leading capital.
    pub cap: usize,
}

impl Lex {
    pub fn total(&self) -> usize {
        self.lower + self.cap
    }
}

/// Count lowercase and capitalized surface occurrences of every alphabetic token.
pub fn lexicon_stats(text: &str) -> HashMap<String, Lex> {
    let mut m: HashMap<String, Lex> = HashMap::new();
    for tok in text.split(|c: char| !c.is_ascii_alphabetic()) {
        if tok.is_empty() {
            continue;
        }
        let key = tok.to_ascii_lowercase();
        let e = m.entry(key).or_insert_with(|| Lex { word: tok.to_ascii_lowercase(), lower: 0, cap: 0 });
        let first = tok.as_bytes()[0];
        if first.is_ascii_uppercase() {
            e.cap += 1;
        } else {
            e.lower += 1;
        }
    }
    m
}

/// Minimum paragraph length kept in the haystack -- MUST match `test_needles.load_story` (>=200),
/// otherwise commonness statistics are measured on text the model never sees.
pub const PARA_MIN: usize = 200;

/// Replicate the harness's filler preparation: strip the Project Gutenberg header and footer, then
/// keep only substantial paragraphs.
///
/// The generator's "common word" statistics must be measured over the SAME text the model reads. The
/// license block repeats words like `copyright`, `terms` and `electronic` hundreds of times, which
/// admitted them into the lexicon as "common English words" while the archive itself never contains
/// them -- seven needles were boilerplate before this was fixed.
pub fn prepare_text(raw: &str) -> String {
    let mut body = raw;
    if let Some(i) = body.find("*** START OF") {
        if let Some(nl) = body[i..].find('\n') {
            body = &body[i + nl + 1..];
        }
    } else if let Some(i) = body.find("***START OF") {
        if let Some(nl) = body[i..].find('\n') {
            body = &body[i + nl + 1..];
        }
    }
    if let Some(i) = body.find("*** END OF") {
        body = &body[..i];
    } else if let Some(i) = body.find("***END OF") {
        body = &body[..i];
    }

    // Paragraphs are blank-line separated; keep only substantial ones, newlines collapsed.
    let mut kept: Vec<String> = Vec::new();
    let mut cur = String::new();
    for line in body.lines() {
        let t = line.trim();
        if t.is_empty() {
            let s = cur.replace('\n', " ");
            if s.trim().len() >= PARA_MIN {
                kept.push(s);
            }
            cur = String::new();
        } else {
            if !cur.is_empty() {
                cur.push(' ');
            }
            cur.push_str(t);
        }
    }
    let s = cur.replace('\n', " ");
    if s.trim().len() >= PARA_MIN {
        kept.push(s);
    }
    kept.join(" ")
}

/// Keep only COMMON words: frequent enough to be ordinary, not so frequent as to be a stopword,
/// written mostly in lowercase (not a proper noun), and inside the length band.
///
/// Order is deterministic: frequency descending, then word ascending, then truncated to
/// `max_lexicon`. HashMap order must never reach the output.
pub fn common_lexicon(stats: &HashMap<String, Lex>, cfg: &Config) -> Vec<Lex> {
    let mut v: Vec<Lex> = stats
        .values()
        .filter(|l| {
            let w: &str = &l.word;
            w.len() >= cfg.min_len
                && w.len() <= cfg.max_len
                && w.bytes().all(|b| b.is_ascii_lowercase())
                && w.chars().any(|c| "aeiou".contains(c))
                && l.total() >= cfg.min_word_hits
                && l.total() <= cfg.max_word_hits
                && l.lower >= l.cap
        })
        .cloned()
        .collect();
    v.sort_by(|a, b| b.total().cmp(&a.total()).then_with(|| a.word.cmp(&b.word)));
    v.truncate(cfg.max_lexicon);
    v
}

#[derive(Debug, Clone)]
pub struct Needle {
    pub word: String,
    pub value: u32,
    /// Fractional document position, 0..1 -- decorrelated from `seq` by permutation.
    pub pos: f64,
    /// Document rank 0..n-1 (permutation image of `seq`).
    pub rank: usize,
    /// Declared interference group; None for isolated items.
    pub group: Option<usize>,
    pub seq: usize,
    /// Always "two-word-key" (<common>-<common>-<key>).
    pub kind: &'static str,
    /// Occurrences in the filler of each common-word element -- the commonness audit.
    pub hits_a: usize,
    pub hits_b: usize,
}

#[derive(Debug, Clone)]
pub struct Config {
    pub n: usize,
    pub seed: u64,
    /// Fraction of needles inside declared interference groups (all triple keys).
    pub interference_frac: f64,
    pub group_size: usize,
    /// Minimum pairwise Levenshtein distance among isolated items.
    pub min_dist: usize,
    pub min_len: usize,
    pub max_len: usize,
    /// Commonness band, measured in the filler text itself.
    pub min_word_hits: usize,
    pub max_word_hits: usize,
    /// Cap on lexicon size (keeps the pool to the ordinary core of the vocabulary).
    pub max_lexicon: usize,
    /// Syllables in the unique key token appended to every needle.
    pub syllables: usize,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            n: 2048,
            seed: 42,
            interference_frac: 0.10,
            group_size: 3,
            min_dist: 3,
            min_len: 5,
            max_len: 10,
            min_word_hits: 20,
            max_word_hits: 400,
            max_lexicon: 6000,
            syllables: 2,
        }
    }
}

#[derive(Debug)]
pub enum Error {
    LexiconTooSmall { need: usize, have: usize, min_word_hits: usize, max_word_hits: usize },
    TooDense { what: String, detail: String },
    GroupBuild { need: usize, attempts: usize },
    GroupSize,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::LexiconTooSmall { need, have, min_word_hits, max_word_hits } => write!(
                f,
                "common-word lexicon has {have} entries, {need} required; widen the commonness band \
                 (currently min_word_hits={min_word_hits}, max_word_hits={max_word_hits}), raise \
                 --max-lexicon, or add books"
            ),
            Error::TooDense { what, detail } => write!(
                f,
                "could not mint {what}: {detail}; lower --min-dist or widen the commonness band"
            ),
            Error::GroupBuild { need, attempts } => write!(
                f,
                "built fewer than {need} interference groups after {attempts} attempts; \
                 the lexicon is too small for compound siblings"
            ),
            Error::GroupSize => write!(f, "group_size must be >= 2"),
        }
    }
}

impl std::error::Error for Error {}

/// Generate the corpus. All randomness comes from `cfg.seed`.
///
/// Key format (owner directive 2026-12-28): every needle key is TWO COMMON WORDS plus a unique
/// KEY token -- `<word_a>-<word_b>-<key>`. Single common words are banned: a common word occurs
/// many times in the story prose, so a "hit" cannot be attributed to the archive entry. The key
/// token comes from the nonce generator and is globally unique across the corpus, so every needle
/// key is unique in the needle list AND occurs exactly once in the prompt document (proven by
/// `corpus-gen prove --document`).
pub fn generate(cfg: &Config, lex: &[Lex]) -> Result<Vec<Needle>, Error> {
    if cfg.group_size < 2 {
        return Err(Error::GroupSize);
    }
    let n = cfg.n;
    let grouped_raw = ((n as f64) * cfg.interference_frac.clamp(0.0, 1.0)) as usize;
    let grouped = grouped_raw - (grouped_raw % cfg.group_size);
    let need_groups = grouped / cfg.group_size;

    if lex.len() < 2 {
        return Err(Error::LexiconTooSmall {
            need: 2,
            have: lex.len(),
            min_word_hits: cfg.min_word_hits,
            max_word_hits: cfg.max_word_hits,
        });
    }

    let mut rng = Rng::new(cfg.seed);
    let mut out: Vec<Needle> = Vec::with_capacity(n);
    let mut used: HashSet<String> = HashSet::new();       // full needle keys
    let mut used_keys: HashSet<String> = HashSet::new();  // third-part key tokens (globally unique)
    let mut used_pairs: HashSet<String> = HashSet::new(); // two-common-word prefixes (unique pairs)
    let mut values: HashSet<u32> = HashSet::new();
    // Isolated items only: interference siblings are deliberately confusable and are excluded from
    // the distance constraint, otherwise "controlled interference" would be impossible to build.
    let mut isolated: Vec<String> = Vec::with_capacity(n);

    fn mint_key(rng: &mut Rng, cfg: &Config, used_keys: &mut HashSet<String>) -> Option<String> {
        for _ in 0..64 {
            let k = nonce(rng, cfg.syllables);
            if used_keys.insert(k.clone()) {
                return Some(k);
            }
        }
        None
    }

    // ---- declared interference: siblings share the first common word (stem), each with its own
    // second word and unique key token.
    let mut g = 0usize;
    let mut gattempts = 0usize;
    while out.len() < grouped {
        gattempts += 1;
        if gattempts > need_groups * 400 + 20_000 {
            return Err(Error::GroupBuild { need: need_groups, attempts: gattempts });
        }
        let stem = &lex[rng.below(lex.len())];
        let mut sib: Vec<(&Lex, String)> = Vec::with_capacity(cfg.group_size);
        let mut picks: HashSet<String> = HashSet::new();
        let mut tries = 0usize;
        while sib.len() < cfg.group_size && tries < 4_000 {
            tries += 1;
            let other = &lex[rng.below(lex.len())];
            if other.word == stem.word || picks.contains(&other.word) {
                continue;
            }
            let pair = format!("{}-{}", stem.word, other.word);
            if used_pairs.contains(&pair) {
                continue;
            }
            let Some(key) = mint_key(&mut rng, cfg, &mut used_keys) else { continue };
            let cand = format!("{pair}-{key}");
            if used.contains(&cand) || conflicts(&used, &cand) {
                used_keys.remove(&key);
                continue;
            }
            picks.insert(other.word.clone());
            used_pairs.insert(pair);
            sib.push((other, key));
        }
        if sib.len() < cfg.group_size {
            // roll back partially minted siblings' bookkeeping is unnecessary: their keys stay
            // used (collision-free), and no Needle was emitted for them.
            continue;
        }
        for (other, key) in sib {
            let cand = format!("{}-{}-{}", stem.word, other.word, key);
            let value = unique_value(&mut rng, &mut values);
            let seq = out.len();
            used.insert(cand.clone());
            out.push(Needle {
                word: cand,
                value,
                pos: 0.0,
                rank: 0,
                group: Some(g),
                seq,
                kind: "two-word-key",
                hits_a: stem.total(),
                hits_b: other.total(),
            });
        }
        g += 1;
    }

    // ---- free items: every key is <common_a>-<common_b>-<unique_key>.
    let mut attempts = 0usize;
    let budget = (n * 4000).max(500_000);
    while out.len() < n {
        attempts += 1;
        if attempts > budget {
            return Err(Error::TooDense {
                what: format!("{} two-common-word+key needles (reached {})", n, out.len()),
                detail: format!("gave up after {attempts} draws at min_dist {}", cfg.min_dist),
            });
        }
        let a = &lex[rng.below(lex.len())];
        let b = &lex[rng.below(lex.len())];
        if a.word == b.word {
            continue;
        }
        let pair = format!("{}-{}", a.word, b.word);
        if used_pairs.contains(&pair) {
            continue;
        }
        let Some(key) = mint_key(&mut rng, cfg, &mut used_keys) else { continue };
        let cand = format!("{pair}-{key}");
        if used.contains(&cand) || conflicts(&used, &cand) {
            used_keys.remove(&key);
            continue;
        }
        if cfg.min_dist > 0 && isolated.iter().any(|x| lev(x, &cand) < cfg.min_dist) {
            used_keys.remove(&key);
            continue;
        }
        let value = unique_value(&mut rng, &mut values);
        let seq = out.len();
        used.insert(cand.clone());
        used_pairs.insert(pair);
        isolated.push(cand.clone());
        out.push(Needle {
            word: cand,
            value,
            pos: 0.0,
            rank: 0,
            group: None,
            seq,
            kind: "two-word-key",
            hits_a: a.total(),
            hits_b: b.total(),
        });
    }

    // ---- DECORRELATE position from index and group: seeded permutation + jitter inside the bucket.
    let mut perm: Vec<usize> = (0..cfg.n).collect();
    for i in (1..cfg.n).rev() {
        let j = rng.below(i + 1);
        perm.swap(i, j);
    }
    let mut seen_ranks: HashSet<usize> = HashSet::with_capacity(cfg.n);
    for item in out.iter_mut() {
        let r = perm[item.seq];
        debug_assert!(seen_ranks.insert(r), "permutation must be a bijection");
        item.rank = r;
        item.pos = (r as f64 + rng.unit()) / cfg.n as f64;
    }
    Ok(out)
}

/// True if `w` is contained in, or contains, any already-accepted needle.
///
/// Levenshtein alone did not catch this: `pulled-alive` vs `alive` is distance 6, which passes
/// min_dist 3, yet the pair is confusable for the model and the corpus proof flagged 1,201 such
/// pairs. Containment is the relation that actually matters for a verbatim-binding test.
fn conflicts(used: &HashSet<String>, w: &str) -> bool {
    used.iter().any(|x| x.contains(w) || w.contains(x.as_str()))
}

fn unique_value(rng: &mut Rng, seen: &mut HashSet<u32>) -> u32 {
    loop {
        let v = rng.range(10_000, 100_000);
        if seen.insert(v) {
            return v;
        }
    }
}

/// Shared answer contract: `<word> => <value>`.
pub fn answer_line(nd: &Needle) -> String {
    format!("{} => {}", nd.word, nd.value)
}

/// (total, two-word-key items, grouped, unique_words, unique_values).
pub fn stats(needles: &[Needle]) -> (usize, usize, usize, usize, usize) {
    let total = needles.len();
    let triple = needles.iter().filter(|x| x.kind == "two-word-key").count();
    let grouped = needles.iter().filter(|x| x.group.is_some()).count();
    let uw = needles.iter().map(|x| x.word.clone()).collect::<HashSet<String>>().len();
    let uv = needles.iter().map(|x| x.value).collect::<HashSet<u32>>().len();
    (total, triple, grouped, uw, uv)
}

/// Std-only JSON writer.
pub fn to_json(cfg: &Config, lexicon_size: usize, needles: &[Needle]) -> String {
    let mut s = String::with_capacity(needles.len() * 140 + 384);
    s.push_str("{\n  \"generator\": \"corpus-gen\",\n  \"key_format\": \"two-common-word+key\",\n  \"params\": {\n");
    s.push_str(&format!(
        "    \"n\": {}, \"seed\": {}, \"interference_frac\": {},\n    \"group_size\": {}, \"min_dist\": {}, \"min_len\": {}, \"max_len\": {},\n    \"min_word_hits\": {}, \"max_word_hits\": {}, \"max_lexicon\": {}, \"syllables\": {}, \"lexicon_size\": {}\n",
        cfg.n, cfg.seed, cfg.interference_frac, cfg.group_size,
        cfg.min_dist, cfg.min_len, cfg.max_len, cfg.min_word_hits, cfg.max_word_hits,
        cfg.max_lexicon, cfg.syllables, lexicon_size
    ));
    s.push_str("  },\n  \"answer_format\": \"<word> => <value>\",\n  \"needles\": [\n");
    for (i, nd) in needles.iter().enumerate() {
        s.push_str(&format!(
            "    {{\"word\": \"{}\", \"value\": {}, \"pos\": {:.6}, \"rank\": {}, \"seq\": {}, \"group\": {}, \"kind\": \"{}\", \"hits_a\": {}, \"hits_b\": {}}}",
            nd.word,
            nd.value,
            nd.pos,
            nd.rank,
            nd.seq,
            match nd.group { Some(x) => x.to_string(), None => "null".to_string() },
            nd.kind,
            nd.hits_a,
            nd.hits_b
        ));
        s.push_str(if i + 1 == needles.len() { "\n" } else { ",\n" });
    }
    s.push_str("  ]\n}\n");
    s
}

#[cfg(test)]
mod boilerplate {
    use super::*;

    /// A paragraph long enough to survive the >=200-char paragraph filter, with `word` repeated so it
    /// clears the commonness floor.
    fn long_para(word: &str) -> String {
        let mut s = String::new();
        while s.len() < 1200 {
            s.push_str(word);
            s.push_str(" of the sea and the wind and the ship ");
        }
        s
    }

    fn raw_book() -> String {
        let mut s = String::new();
        // Top matter before the START marker.
        for _ in 0..40 {
            s.push_str("copyright terms electronic license agreement\n");
        }
        s.push_str("*** START OF THE PROJECT GUTENBERG EBOOK 2701 ***\n\n");
        s.push_str(&long_para("harbour"));
        s.push_str("\n\n");
        s.push_str("A short TOC line.\n\n"); // under PARA_MIN -> dropped
        s.push_str(&long_para("whale"));
        s.push_str("\n\n");
        s.push_str("*** END OF THE PROJECT GUTENBERG EBOOK 2701 ***\n");
        for _ in 0..60 {
            s.push_str("copyright terms electronic license agreement\n");
        }
        s
    }

    #[test]
    fn header_footer_and_cruft_are_stripped() {
        let out = prepare_text(&raw_book());
        assert!(!out.contains("copyright"), "license text survived stripping");
        assert!(!out.contains("electronic license"), "license text survived stripping");
        assert!(out.contains("harbour") && out.contains("whale"), "prose was lost");
        assert!(!out.contains("A short TOC line"), "short paragraph was kept");
    }

    #[test]
    fn license_words_cannot_become_common_needles() {
        let cfg = Config {
            min_word_hits: 20,
            max_word_hits: 900,
            min_len: 5,
            max_len: 10,
            ..Default::default()
        };
        let stats = lexicon_stats(&prepare_text(&raw_book()));
        let lex = common_lexicon(&stats, &cfg);
        let words: Vec<&str> = lex.iter().map(|l| l.word.as_str()).collect();
        assert!(!words.contains(&"copyright"), "boilerplate word entered the lexicon");
        assert!(!words.contains(&"electronic"), "boilerplate word entered the lexicon");
        assert!(!words.contains(&"license"), "boilerplate word entered the lexicon");
        assert!(words.contains(&"harbour"), "genuine prose word missing");
    }

    #[test]
    fn para_min_matches_the_harness_contract() {
        // Coupled to test_needles.load_story's `len(x) >= 200` filter on purpose.
        assert_eq!(PARA_MIN, 200);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Fixture text built to exercise the commonness band, the stopword cap and proper nouns.
    /// Every ordinary word occurs `each` times; one word is stopword-frequent; one is rare; one
    /// appears only capitalized.
    fn fixture_text() -> String {
        let common = [
            "harbour", "lantern", "pebble", "cobalt", "meadow", "thistle", "glacier", "willow",
            "basalt", "saffron", "lagoon", "cinder", "poplar", "quiver", "marmot", "jasper",
            "garnet", "prairie", "summit", "walnut", "kettle", "marble", "timber", "beetle",
            "corvid", "gypsum", "falcon", "velvet", "anvil", "tundra", "opulent", "singular",
            "altitude", "ballast", "carnival", "continue", "damask", "furnace", "granary",
            "indigo", "jackal", "kimono", "liberty", "molecule", "nominal", "orchard", "panorama",
            "quinine", "ribbon", "sandals", "theatre", "umbrella", "village", "warbler", "zealous",
            "abandon", "blossom", "cabbage", "dolphin", "elephant", "feather", "glasses", "hammer",
            "jellyfish", "kangaroo", "lemonade", "mountain", "orange", "penguin", "raccoon",
            "sparrow", "universe", "volcano", "walrus", "anchor", "basket", "candle", "curious",
            "diamond", "electron", "farewell", "grandeur", "horizon", "journal", "kingdom",
            "laborer", "messenger", "navigator", "objective", "patient", "question", "silence",
            "treasure", "vehicle", "capture", "chapter", "country", "dictionary", "example",
        ];
        let mut s = String::new();
        for _ in 0..25 {
            for w in common.iter() {
                s.push_str(w);
                s.push_str(" ");
            }
            s.push_str("the the the the "); // stopword-level frequency
            s.push_str("Ahab Ahab Ahab Ahab "); // capitalized only -> proper noun
            s.push('\n');
        }
        s.push_str("obtuse obtuse obtuse "); // too rare to be a common needle
        s
    }

    fn cfg_small() -> Config {
        Config {
            n: 64,
            seed: 7,
            interference_frac: 0.15,
            group_size: 3,
            min_dist: 2,
            min_len: 5,
            max_len: 12,
            min_word_hits: 10,
            max_word_hits: 900,
            max_lexicon: 5000,
            syllables: 2,
        }
    }

    fn fixture_lex() -> Vec<Lex> {
        let stats = lexicon_stats(&fixture_text());
        common_lexicon(&stats, &cfg_small())
    }

    #[test]
    fn commonness_band_keeps_common_and_drops_stopword_rare_and_proper() {
        let stats = lexicon_stats(&fixture_text());
        let lex = common_lexicon(&stats, &cfg_small());
        let words: Vec<&str> = lex.iter().map(|l| l.word.as_str()).collect();
        assert!(words.contains(&"harbour"), "common word was excluded");
        assert!(!words.contains(&"the"), "stopword-level word must not be a needle");
        assert!(!words.contains(&"obtuse"), "rare word must not be a needle");
        assert!(!words.contains(&"ahab"), "proper noun (capitalized-only) must not be a needle");
    }

    #[test]
    fn every_key_is_two_common_words_plus_a_unique_key() {
        let cfg = cfg_small();
        let lex = fixture_lex();
        let set: HashSet<&String> = lex.iter().map(|l| &l.word).collect();
        let nd = generate(&cfg, &lex).expect("generate");
        assert_eq!(nd.len(), 64);
        let mut keys: HashSet<String> = HashSet::new();
        let mut pairs: HashSet<String> = HashSet::new();
        let mut words: HashSet<String> = HashSet::new();
        for x in &nd {
            assert_eq!(x.kind, "two-word-key", "unexpected kind on {}", x.word);
            let parts: Vec<&str> = x.word.split('-').collect();
            assert_eq!(parts.len(), 3, "key must be word-word-key: {}", x.word);
            assert!(set.contains(&parts[0].to_string()), "unknown first word {}", parts[0]);
            assert!(set.contains(&parts[1].to_string()), "unknown second word {}", parts[1]);
            assert_ne!(parts[0], parts[1], "two common words must differ: {}", x.word);
            assert!(x.hits_a >= cfg.min_word_hits && x.hits_b >= cfg.min_word_hits,
                    "common-word component is not common: {}", x.word);
            assert!(x.hits_a <= cfg.max_word_hits && x.hits_b <= cfg.max_word_hits,
                    "stopword-level component: {}", x.word);
            assert!(parts[2].chars().all(|c| c.is_ascii_lowercase()), "bad key token: {}", parts[2]);
            assert!(keys.insert(parts[2].to_string()), "duplicate key token: {}", parts[2]);
            assert!(pairs.insert(format!("{}-{}", parts[0], parts[1])), "duplicate word pair: {}", x.word);
            assert!(words.insert(x.word.clone()), "duplicate full key: {}", x.word);
        }
        let any_single = nd.iter().filter(|x| x.word.split('-').count() == 1).count();
        assert_eq!(any_single, 0, "single common-word keys are banned");
        let (total, triple, grouped, uw, uv) = stats(&nd);
        assert_eq!(total, 64);
        assert_eq!(triple, 64);
        assert_eq!(uw, 64);
        assert_eq!(uv, 64);
        assert!(grouped > 0 && grouped % cfg.group_size == 0);
    }

    #[test]
    fn words_unique_values_unique_and_isolated_far_apart() {
        let lex = fixture_lex();
        let nd = generate(&cfg_small(), &lex).expect("generate");
        let u: HashSet<&String> = nd.iter().map(|x| &x.word).collect();
        assert_eq!(u.len(), nd.len(), "words must be unique");
        assert!(nd.iter().all(|x| (10_000..100_000).contains(&x.value)));
        let iso: Vec<&Needle> = nd.iter().filter(|x| x.group.is_none()).collect();
        for (i, a) in iso.iter().enumerate() {
            for b in iso.iter().skip(i + 1) {
                assert!(lev(&a.word, &b.word) >= cfg_small().min_dist, "{} vs {}", a.word, b.word);
            }
        }
    }

    #[test]
    fn deterministic_and_rank_is_a_bijection() {
        let lex = fixture_lex();
        let a = generate(&cfg_small(), &lex).unwrap();
        let b = generate(&cfg_small(), &lex).unwrap();
        let key = |v: &Vec<Needle>| v.iter().map(|x| (x.word.clone(), x.value, x.rank)).collect::<Vec<_>>();
        assert_eq!(key(&a), key(&b));
        let ranks: HashSet<usize> = a.iter().map(|x| x.rank).collect();
        assert_eq!(ranks.len(), a.len());
        for x in &a {
            assert!(x.pos >= x.rank as f64 / a.len() as f64
                    && x.pos < (x.rank + 1) as f64 / a.len() as f64);
        }
    }

    #[test]
    fn interference_siblings_share_first_word_and_do_not_clump() {
        let mut c = cfg_small();
        c.n = 60;
        c.interference_frac = 0.3;
        c.min_dist = 1;
        let lex = fixture_lex();
        let nd = generate(&c, &lex).expect("generate");
        let grouped: Vec<&Needle> = nd.iter().filter(|x| x.group.is_some()).collect();
        assert!(!grouped.is_empty(), "expected declared interference groups");
        // siblings share their first common word; every key is word-word-key
        for gid in 0..3 {
            let fam: Vec<&Needle> = grouped.iter().cloned().filter(|x| x.group == Some(gid)).collect();
            if fam.is_empty() {
                continue;
            }
            let first: Vec<String> = fam.iter().map(|x| x.word.split('-').next().unwrap().to_string()).collect();
            assert!(first.windows(2).all(|w| w[0] == w[1]), "siblings differ in stem: {first:?}");
            let mut r: Vec<usize> = fam.iter().map(|x| x.rank).collect();
            r.sort_unstable();
            if r.len() >= 2 {
                assert!(r.windows(2).all(|w| w[1] - w[0] > 1), "siblings adjacent in document: {r:?}");
            }
        }
        // grouped class must be spread like everything else
        let mut by_rank: Vec<&Needle> = nd.iter().collect();
        by_rank.sort_by_key(|x| x.rank);
        let head = &by_rank[..by_rank.len() / 10];
        let g = head.iter().filter(|x| x.group.is_some()).count() as f64 / head.len() as f64;
        let all = grouped.len() as f64 / nd.len() as f64;
        assert!((g - all).abs() < 0.4, "grouped clumped at head: {g} vs {all}");
    }

    #[test]
    fn answer_grammar_cannot_be_matched_by_prose() {
        let lex = fixture_lex();
        let nd = generate(&cfg_small(), &lex).unwrap();
        assert!(answer_line(&nd[0]).contains(" => "));
        for raw in ["numbers: 93810", "Archive: 44438", "harbour: 12345"] {
            assert!(!raw.contains(" => "), "prose must not carry the answer delimiter");
        }
    }

    #[test]
    fn undersized_lexicon_errors_loudly() {
        let tiny: Vec<Lex> = vec![Lex { word: "harbour".into(), lower: 50, cap: 0 }];
        let e = generate(&cfg_small(), &tiny).unwrap_err();
        assert!(matches!(e, Error::LexiconTooSmall { .. }), "expected LexiconTooSmall, got {e}");
    }

    #[test]
    fn group_size_below_two_is_rejected() {
        let lex = fixture_lex();
        let mut c = cfg_small();
        c.group_size = 1;
        assert!(matches!(generate(&c, &lex), Err(Error::GroupSize)));
    }
}