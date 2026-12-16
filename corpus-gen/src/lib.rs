//! Needle corpus for the long-context verbatim-recall gate.
//!
//! Why this exists: the legacy generator (`test_needles.py::gen_needles`) built codewords from index
//! arithmetic (`base[i%39]-tag(i/39)-suff[i%5]`) and embedded item `i` at a position monotonic in `i`,
//! so each "family" was a contiguous block of the document (measured 2026-12-16: 39 items spanning
//! 0.000..0.019, next family 0.019..0.038, and so on). Every failure on the DS4.1-Flash lane clustered
//! inside ONE family -- which is exactly what a LOCALISED KV/cache defect looks like when families are
//! contiguous. The test could not separate a spatial defect from a family artefact.
//!
//! This generator removes that confound and keeps the corpus honest:
//!   * 7/8 of needles are REAL English words taken from the filler books' own vocabulary (owner
//!     directive 2026-12-16: invented words are not acceptable). They are randomly selected and unique,
//!     and filtered to rare words (`max_filler_hits`) so an archive entry is not confusable with
//!     incidental prose occurrences of the same word;
//!   * the remaining 1/8 may be pronounceable nonce codewords, which probe pure verbatim recall with no
//!     lexical cue;
//!   * selected items are unique and pairwise at least `min_dist` apart in Levenshtein distance, so
//!     accidental near-twins cannot be mistaken for declared interference;
//!   * placement is a seeded permutation, decorrelating document position from index and from group;
//!   * interference is DECLARED and counted: real-word siblings share a `group_prefix`-length stem;
//!   * the answer contract is `<word> => <value>` -- a delimiter that cannot occur in reasoning prose,
//!     which is what made the old `word: 12345` grammar score "fabricated" codewords from sentences like
//!     "numbers: 93810".
//!
//! Inherited from the 2026-10-05 spec: filler is real prose from `corpus/`, unique random 5-digit
//! values, per-needle exact-match grading, pinned seeds, balanced construction.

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

/// One pronounceable nonce -- used ONLY for the 1/8 invented quota.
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

/// Occurrence counts of every lowercase alphabetic token in `text`.
pub fn token_counts(text: &str) -> HashMap<String, usize> {
    let mut m: HashMap<String, usize> = HashMap::new();
    for tok in text.split(|c: char| !c.is_ascii_alphabetic()) {
        if tok.is_empty() {
            continue;
        }
        let w = tok.to_ascii_lowercase();
        *m.entry(w).or_insert(0) += 1;
    }
    m
}

/// (word, filler occurrences) -- deterministic order: sorted by (hits, word), never HashMap order.
pub type Pool = Vec<(String, usize)>;

/// Real-word candidate pool from the filler text, filtered to rare, plausible words.
pub fn english_pool(counts: &HashMap<String, usize>, min_len: usize, max_len: usize, max_filler_hits: usize) -> Pool {
    let mut v: Vec<(usize, String)> = counts
        .iter()
        .filter(|(w, c)| {
            w.len() >= min_len
                && w.len() <= max_len
                && **c <= max_filler_hits
                && w.bytes().all(|b| b.is_ascii_lowercase())
                && w.chars().any(|ch| "aeiou".contains(ch))
        })
        .map(|(w, c)| (*c, w.clone()))
        .collect();
    v.sort();
    v.into_iter().map(|(c, w)| (w, c)).collect()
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
    /// True only for the 1/8 invented-codeword quota.
    pub invented: bool,
    /// Occurrences of the word in the filler books (0 for invented) -- the rarity audit.
    pub filler_hits: usize,
}

#[derive(Debug, Clone)]
pub struct Config {
    pub n: usize,
    pub seed: u64,
    /// Fraction of needles that must be real English words (owner: 7/8 = 0.875).
    pub real_frac: f64,
    /// Fraction of the real set placed in declared interference groups.
    pub interference_frac: f64,
    pub group_size: usize,
    /// Minimum pairwise Levenshtein distance among isolated items.
    pub min_dist: usize,
    pub min_len: usize,
    pub max_len: usize,
    /// Eligibility ceiling on filler occurrences (rarity).
    pub max_filler_hits: usize,
    /// Shared stem length for declared interference siblings.
    pub group_prefix: usize,
    /// Syllables for the invented quota.
    pub syllables: usize,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            n: 2048,
            seed: 42,
            real_frac: 0.875,
            interference_frac: 0.10,
            group_size: 3,
            min_dist: 3,
            min_len: 6,
            max_len: 12,
            max_filler_hits: 2,
            group_prefix: 5,
            syllables: 2,
        }
    }
}

#[derive(Debug)]
pub enum Error {
    PoolTooSmall { need: usize, have: usize, max_filler_hits: usize },
    TooDense { what: String, detail: String },
    NotEnoughFamilies { need: usize, have: usize, group_prefix: usize },
    GroupSize,
    BadRatio,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::PoolTooSmall { need, have, max_filler_hits } => write!(
                f,
                "real-word pool has {have} eligible words, {need} required; raise --max-filler-hits \
                 (now {max_filler_hits}), widen --min-len/--max-len, or add books to corpus/"
            ),
            Error::TooDense { what, detail } => {
                write!(f, "could not mint {what}: {detail}; lower --min-dist or enlarge the pool")
            }
            Error::NotEnoughFamilies { need, have, group_prefix } => write!(
                f,
                "only {have} prefix families of size>=group_size at --group-prefix {group_prefix}, \
                 {need} required; lower --group-prefix or raise --max-filler-hits"
            ),
            Error::GroupSize => write!(f, "group_size must be >= 2"),
            Error::BadRatio => write!(f, "real_frac must be within 0..=1"),
        }
    }
}

impl std::error::Error for Error {}

/// Generate the corpus. All randomness comes from `cfg.seed`; `pool` order is already deterministic.
pub fn generate(cfg: &Config, pool: &Pool) -> Result<Vec<Needle>, Error> {
    if cfg.group_size < 2 {
        return Err(Error::GroupSize);
    }
    if !(0.0..=1.0).contains(&cfg.real_frac) {
        return Err(Error::BadRatio);
    }
    let real_target = ((cfg.n as f64) * cfg.real_frac) as usize;
    let inv_target = cfg.n - real_target;
    let grouped_raw = ((real_target as f64) * cfg.interference_frac.clamp(0.0, 1.0)) as usize;
    let grouped = grouped_raw - (grouped_raw % cfg.group_size);
    let iso_real_target = real_target - grouped;
    let need_groups = grouped / cfg.group_size;

    if pool.len() < real_target + 1 {
        return Err(Error::PoolTooSmall {
            need: real_target,
            have: pool.len(),
            max_filler_hits: cfg.max_filler_hits,
        });
    }

    let mut rng = Rng::new(cfg.seed);
    let mut out: Vec<Needle> = Vec::with_capacity(cfg.n);
    let mut words: HashSet<String> = HashSet::new();
    let mut values: HashSet<u32> = HashSet::new();

    // Deterministic shuffle of the eligible pool.
    let mut cand: Vec<(String, usize)> = pool.to_vec();
    for i in (1..cand.len()).rev() {
        let j = rng.below(i + 1);
        cand.swap(i, j);
    }

    // Reserve interference families BEFORE the isolated pass. Computing them afterwards let the
    // isolated selection consume siblings and drop a family below group_size, which failed valid
    // requests that had enough families in the pool.
    let mut by_prefix: HashMap<String, Vec<String>> = HashMap::new();
    for (w, _) in cand.iter() {
        let p: String = w.chars().take(cfg.group_prefix).collect();
        by_prefix.entry(p).or_default().push(w.clone());
    }
    let mut fams: Vec<Vec<String>> = by_prefix
        .into_values()
        .filter(|v| v.len() >= cfg.group_size)
        .map(|mut v| {
            v.sort();
            v.into_iter().take(cfg.group_size).collect()
        })
        .collect();
    fams.sort(); // HashMap iteration order must never reach the output
    if fams.len() < need_groups {
        return Err(Error::NotEnoughFamilies {
            need: need_groups,
            have: fams.len(),
            group_prefix: cfg.group_prefix,
        });
    }
    for i in (1..fams.len()).rev() {
        let j = rng.below(i + 1);
        fams.swap(i, j);
    }
    let fams: Vec<Vec<String>> = fams.into_iter().take(need_groups).collect();
    let reserved: HashSet<String> = fams.iter().flatten().cloned().collect();

    // ---- isolated REAL words, unique and pairwise far apart (never borrowing a reserved sibling)
    let mut accepted = 0usize;
    for (w, hits) in cand.iter() {
        if out.len() >= iso_real_target {
            break;
        }
        if words.contains(w) || reserved.contains(w) {
            continue;
        }
        if cfg.min_dist > 0
            && out.iter().any(|x| x.group.is_none() && lev(&x.word, w) < cfg.min_dist)
        {
            continue;
        }
        let value = unique_value(&mut rng, &mut values);
        let seq = out.len();
        words.insert(w.clone());
        out.push(Needle {
            word: w.clone(),
            value,
            pos: 0.0,
            rank: 0,
            group: None,
            seq,
            invented: false,
            filler_hits: *hits,
        });
        accepted += 1;
    }
    if out.len() < iso_real_target {
        return Err(Error::TooDense {
            what: format!("{iso_real_target} isolated real words"),
            detail: format!("accepted {accepted} at min_dist {}", cfg.min_dist),
        });
    }

    // ---- declared interference among REAL words: siblings are the pre-reserved prefix families.
    let mut g = 0usize;
    for fam in fams {
        if out.len() >= real_target {
            break;
        }
        let mut picked: Vec<String> = Vec::with_capacity(cfg.group_size);
        for w in fam.iter() {
            if picked.len() >= cfg.group_size {
                break;
            }
            if !words.contains(w) {
                picked.push(w.clone());
            }
        }
        if picked.len() < cfg.group_size {
            continue;
        }
        for w in picked {
            let value = unique_value(&mut rng, &mut values);
            let seq = out.len();
            words.insert(w.clone());
            out.push(Needle {
                word: w,
                value,
                pos: 0.0,
                rank: 0,
                group: Some(g),
                seq,
                invented: false,
                filler_hits: 0,
            });
        }
        g += 1;
    }
    if out.len() < real_target {
        return Err(Error::TooDense {
            what: format!("{real_target} real words"),
            detail: format!("reached {} via prefix families", out.len()),
        });
    }

    // ---- invented codeword quota (1/8)
    let mut guard = 0usize;
    let budget = (inv_target * 8000).max(400_000);
    while out.len() < cfg.n {
        guard += 1;
        if guard > budget {
            return Err(Error::TooDense {
                what: format!("{inv_target} invented codewords"),
                detail: format!("gave up after {guard} draws at min_dist {}", cfg.min_dist),
            });
        }
        let w = nonce(&mut rng, cfg.syllables);
        if words.contains(&w) {
            continue;
        }
        if cfg.min_dist > 0 && out.iter().any(|x| x.group.is_none() && lev(&x.word, &w) < cfg.min_dist) {
            continue;
        }
        let value = unique_value(&mut rng, &mut values);
        let seq = out.len();
        words.insert(w.clone());
        out.push(Needle {
            word: w,
            value,
            pos: 0.0,
            rank: 0,
            group: None,
            seq,
            invented: true,
            filler_hits: 0,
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

/// (real, invented, grouped, unique_values) for the qualification record.
pub fn stats(needles: &[Needle]) -> (usize, usize, usize, usize) {
    let real = needles.iter().filter(|x| !x.invented).count();
    let inv = needles.len() - real;
    let grouped = needles.iter().filter(|x| x.group.is_some()).count();
    let uv = needles.iter().map(|x| x.value).collect::<HashSet<u32>>().len();
    (real, inv, grouped, uv)
}

/// Std-only JSON writer.
pub fn to_json(cfg: &Config, needles: &[Needle]) -> String {
    let mut s = String::with_capacity(needles.len() * 120 + 320);
    s.push_str("{\n  \"generator\": \"corpus-gen\",\n  \"params\": {\n");
    s.push_str(&format!(
        "    \"n\": {}, \"seed\": {}, \"real_frac\": {}, \"interference_frac\": {}, \"group_size\": {},\n    \"min_dist\": {}, \"min_len\": {}, \"max_len\": {}, \"max_filler_hits\": {}, \"group_prefix\": {}, \"syllables\": {}\n",
        cfg.n, cfg.seed, cfg.real_frac, cfg.interference_frac, cfg.group_size, cfg.min_dist,
        cfg.min_len, cfg.max_len, cfg.max_filler_hits, cfg.group_prefix, cfg.syllables
    ));
    s.push_str("  },\n  \"answer_format\": \"<word> => <value>\",\n  \"needles\": [\n");
    for (i, nd) in needles.iter().enumerate() {
        s.push_str(&format!(
            "    {{\"word\": \"{}\", \"value\": {}, \"pos\": {:.6}, \"rank\": {}, \"seq\": {}, \"group\": {}, \"invented\": {}, \"filler_hits\": {}}}",
            nd.word,
            nd.value,
            nd.pos,
            nd.rank,
            nd.seq,
            match nd.group { Some(g) => g.to_string(), None => "null".to_string() },
            nd.invented,
            nd.filler_hits
        ));
        s.push_str(if i + 1 == needles.len() { "\n" } else { ",\n" });
    }
    s.push_str("  ]\n}\n");
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Fixture "book": real English words, each appearing at most twice so the rarity filter admits it.
    fn fixture_book() -> String {
        let words = [
            "lantern", "harbour", "pebble", "cobalt", "meadow", "thistle", "glacier", "ember",
            "willow", "basalt", "saffron", "lagoon", "cinder", "poplar", "quiver", "marmot",
            "jasper", "garnet", "prairie", "summit", "walnut", "kettle", "marble", "timber",
            "beetle", "corvid", "gypsum", "falcon", "cedar", "velvet", "anvil", "tundra",
            "opulent", "singular", "altitude", "ballast", "carnival", "continue", "damask",
            "furnace", "granary", "indigo", "jackal", "kimono", "liberty", "molecule", "nominal",
            "orchard", "panorama", "quinine", "ribbon", "sandals", "theatre", "umbrella",
            "village", "warbler", "yachting", "zealous", "abandon", "blossom", "cabbage",
            "dolphin", "elephant", "feathers", "glasses", "hammer", "jellyfish", "kangaroo",
            "lemonade", "mountain", "nightingale", "penguin", "raccoon", "sparrow", "turquoise",
            "universe", "volcano", "walrus", "xylophone", "yielding", "anchor", "basket",
            "candle", "curious", "diamond", "electron", "farewell", "grandeur", "horizon",
            "inquirer", "journal", "kingdom", "laborer", "messenger", "navigator", "objective",
            "patient", "question", "revolution", "silence", "treasure", "unity", "vehicle",
            // Deliberate prefix families so the fixture can exercise DECLARED interference: each
            // triple shares its first four characters, which is what group siblings must do.
            "sparse", "sparkle", "consider", "constant", "consent", "review", "revive", "revision",
            "beauty", "beauteous", "beautify", "merchant", "mercury", "merchandise", "replace",
            "replay", "reply", "villain", "villager", "vignette", "wonder", "wonderful", "wondrous",
        ];
        let mut s = String::new();
        for (i, w) in words.iter().enumerate() {
            s.push_str(&format!("the {} of {} was noted, ", w, words[(i + 13) % words.len()]));
            if i % 9 == 0 {
                s.push('\n');
            }
        }
        s
    }

    fn fixture_pool() -> Pool {
        let counts = token_counts(&fixture_book());
        english_pool(&counts, 5, 12, 2)
    }

    fn cfg_small() -> Config {
        Config {
            n: 64,
            seed: 7,
            real_frac: 0.875,
            interference_frac: 0.0,
            group_size: 3,
            min_dist: 2,
            min_len: 5,
            max_len: 12,
            max_filler_hits: 2,
            group_prefix: 4,
            syllables: 2,
        }
    }

    #[test]
    fn ratio_is_seven_eighths_real_one_eighth_invented() {
        let pool = fixture_pool();
        assert!(pool.len() > 60, "fixture pool too small: {}", pool.len());
        let nd = generate(&cfg_small(), &pool).expect("generate");
        let (real, inv, _, _) = stats(&nd);
        assert_eq!(nd.len(), 64);
        assert_eq!(real, 56, "7/8 of 64 must be real English words");
        assert_eq!(inv, 8, "1/8 may be invented codewords");
    }

    #[test]
    fn real_needles_all_come_from_the_book_vocabulary() {
        let pool = fixture_pool();
        let set: HashSet<&String> = pool.iter().map(|(w, _)| w).collect();
        let nd = generate(&cfg_small(), &pool).expect("generate");
        for x in nd.iter().filter(|n| !n.invented) {
            assert!(set.contains(&x.word), "real needle {} is not a book word", x.word);
            assert!(!x.word.chars().all(|c| "bcdfghjklmnpqrstvwxz".contains(c)));
        }
    }

    #[test]
    fn invented_quota_never_borrows_a_pool_word() {
        let pool = fixture_pool();
        let set: HashSet<&String> = pool.iter().map(|(w, _)| w).collect();
        let nd = generate(&cfg_small(), &pool).expect("generate");
        for x in nd.iter().filter(|n| n.invented) {
            assert!(!set.contains(&x.word), "invented quota picked a real word: {}", x.word);
        }
    }

    #[test]
    fn words_unique_values_unique_and_far_apart() {
        let pool = fixture_pool();
        let nd = generate(&cfg_small(), &pool).expect("generate");
        let u: HashSet<&String> = nd.iter().map(|x| &x.word).collect();
        assert_eq!(u.len(), nd.len(), "words must be unique");
        let v: HashSet<u32> = nd.iter().map(|x| x.value).collect();
        assert_eq!(v.len(), nd.len(), "values must be unique");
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
        let pool = fixture_pool();
        let a = generate(&cfg_small(), &pool).unwrap();
        let b = generate(&cfg_small(), &pool).unwrap();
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
    fn groups_do_not_clump_in_document_order() {
        // Regression test for the legacy confound: contiguous families made a localised defect
        // indistinguishable from a family artefact.
        let mut c = cfg_small();
        c.n = 60;
        c.interference_frac = 0.5;
        c.min_dist = 1;
        let pool = fixture_pool();
        let nd = generate(&c, &pool).expect("generate");
        let grouped: Vec<&Needle> = nd.iter().filter(|x| x.group.is_some()).collect();
        assert!(!grouped.is_empty(), "expected declared interference groups");
        let mut by_rank: Vec<&Needle> = nd.iter().collect();
        by_rank.sort_by_key(|x| x.rank);
        let head = &by_rank[..by_rank.len() / 10];
        let g = head.iter().filter(|x| x.group.is_some()).count() as f64 / head.len() as f64;
        let all = grouped.len() as f64 / nd.len() as f64;
        assert!((g - all).abs() < 0.4, "grouped clumped at head: {g} vs {all}");
        for gid in 0..3 {
            let mut r: Vec<usize> = nd.iter().filter(|x| x.group == Some(gid)).map(|x| x.rank).collect();
            r.sort_unstable();
            if r.len() >= 2 {
                assert!(r.windows(2).all(|w| w[1] - w[0] > 1), "siblings adjacent: {r:?}");
            }
        }
        // siblings must share the declared stem
        let fam: Vec<&Needle> = nd.iter().filter(|x| x.group == Some(0)).collect();
        if fam.len() >= 2 {
            let stem: String = fam[0].word.chars().take(c.group_prefix).collect();
            assert!(fam.iter().all(|x| x.word.starts_with(&stem.as_str())),
                    "siblings do not share stem {stem}: {:?}", fam.iter().map(|x| &x.word).collect::<Vec<_>>());
        }
    }

    #[test]
    fn answer_grammar_cannot_be_matched_by_prose() {
        let pool = fixture_pool();
        let nd = generate(&cfg_small(), &pool).unwrap();
        assert!(answer_line(&nd[0]).contains(" => "));
        for raw in ["numbers: 93810", "Archive: 44438", "lantern: 12345", "Differences: 14592"] {
            assert!(!raw.contains(" => "), "prose must not carry the answer delimiter");
        }
    }

    #[test]
    fn pool_smaller_than_quota_errors_loudly() {
        let tiny: Pool = vec![("lantern".to_string(), 1), ("meadow".to_string(), 2)];
        let e = generate(&cfg_small(), &tiny).unwrap_err();
        assert!(matches!(e, Error::PoolTooSmall { .. }), "expected PoolTooSmall, got {e}");
    }

    #[test]
    fn rarity_filter_is_enforced() {
        // Words appearing more than max_filler_hits times must not be eligible.
        let mut counts = HashMap::new();
        counts.insert("commonword".to_string(), 500usize);
        counts.insert("rarewordx".to_string(), 1usize);
        let pool = english_pool(&counts, 5, 12, 2);
        let words: Vec<&String> = pool.iter().map(|(w, _)| w).collect();
        assert!(!words.contains(&&"commonword".to_string()), "frequent word leaked into the pool");
        assert!(words.contains(&&"rarewordx".to_string()), "rare word was wrongly excluded");
    }
}
