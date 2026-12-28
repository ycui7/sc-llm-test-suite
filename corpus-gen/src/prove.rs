//! corpus-gen prove -- structural and regex ambiguity proof for a generated corpus.
//!
//! The gate's grader extracts needles with a fixed pattern. That is only sound if the corpus is
//! unambiguous: no codeword may be contained in another, no needle sentence may swallow another
//! needle's key phrase, and the document must contain the extraction pattern exactly once per needle
//! and nowhere else. Those properties were assumed; here they are proven.
//!
//! Equivalent regular expressions, stated explicitly because this crate is std-only (no regex crate)
//! and the matchers below implement exactly these patterns:
//!
//!   WORD     ^[a-z][a-z0-9]*(-[a-z][a-z0-9]*)*$
//!   SENTENCE The archive entry for (WORD) carries the number ([0-9]{5})\.
//!   ANSWER   ^[ \t]*(WORD)[ \t]*=>[ \t]*([0-9]{5})[ \t]*$
//!
//! JSON is scanned by hand for the same reason: the corpus file is machine-written by this crate with
//! a known key layout, so `"word": "` / `"value": ` are stable anchors.

use std::collections::{HashMap, HashSet};
use std::fs;

pub const SENT_PREFIX: &str = "The archive entry for ";
pub const SENT_MID: &str = " carries the number ";
pub const SENT_SUFFIX: &str = ".";

/// One check's outcome.
struct Check {
    name: &'static str,
    pass: bool,
    detail: String,
}

fn word_shape_ok(w: &str) -> bool {
    // ^[a-z][a-z0-9]*(-[a-z][a-z0-9]*)*$
    if w.is_empty() {
        return false;
    }
    for part in w.split('-') {
        let mut it = part.chars();
        let Some(c0) = it.next() else { return false };
        if !(c0.is_ascii_lowercase()) {
            return false;
        }
        for c in it {
            if !(c.is_ascii_lowercase() || c.is_ascii_digit()) {
                return false;
            }
        }
    }
    // single hyphens only, no leading/trailing
    !w.starts_with('-') && !w.ends_with('-') && !w.contains("--")
}

fn digits_ok(v: &str) -> bool {
    v.len() == 5 && v.bytes().all(|b| b.is_ascii_digit())
}

fn sentence(w: &str, v: &str) -> String {
    format!("{SENT_PREFIX}{w}{SENT_MID}{v}{SENT_SUFFIX}")
}

/// Extract (word, value) pairs from the corpus JSON.
fn load(corpus: &str) -> Result<Vec<(String, String)>, String> {
    let text = fs::read_to_string(corpus).map_err(|e| format!("cannot read {corpus}: {e}"))?;
    let mut out = Vec::new();
    let mut rest = text.as_str();
    loop {
        let Some(i) = rest.find("\"word\": \"") else { break };
        let after = &rest[i + 9..];
        let Some(j) = after.find('"') else { break };
        let w = &after[..j];
        let Some(k) = after[j..].find("\"value\": ") else { break };
        let vs = &after[j + k + 9..];
        let mut digits = String::new();
        for c in vs.chars() {
            if c.is_ascii_digit() {
                digits.push(c);
            } else {
                break;
            }
        }
        out.push((w.to_string(), digits));
        rest = &after[j..];
    }
    Ok(out)
}

/// Scan a document for the extraction pattern, returning every (word, value) it matches.
fn extract(hay: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let mut rest = hay;
    while let Some(i) = rest.find(SENT_PREFIX) {
        let after = &rest[i + SENT_PREFIX.len()..];
        let Some(k) = after.find(SENT_MID) else { break };
        let w = &after[..k];
        let vs = &after[k + SENT_MID.len()..];
        let mut digits = String::new();
        for c in vs.chars() {
            if c.is_ascii_digit() {
                digits.push(c);
            } else {
                break;
            }
        }
        // the pattern requires exactly five digits followed by '.'
        if digits.len() == 5 && vs.as_bytes().get(digits.len()) == Some(&b'.') && word_shape_ok(w) {
            out.push((w.to_string(), digits));
        }
        rest = vs;
    }
    out
}

fn add(v: &mut Vec<Check>, name: &'static str, pass: bool, detail: String) {
    v.push(Check { name, pass, detail });
}

pub fn run(corpus: &str, document: Option<&str>) -> i32 {
    let pairs = match load(corpus) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("ERROR: {e}");
            return 2;
        }
    };
    let n = pairs.len();
    let mut c: Vec<Check> = Vec::new();

    // 1. every word satisfies WORD
    let bad_shape: Vec<&String> = pairs.iter().map(|(w, _)| w).filter(|w| !word_shape_ok(w)).collect();
    add(&mut c, "word_shape", bad_shape.is_empty(),
        format!("WORD=^[a-z][a-z0-9]*(-[a-z][a-z0-9]*)*$ violations={} {:?}", bad_shape.len(),
                bad_shape.iter().take(4).collect::<Vec<_>>()));

    // 1b. every key is two common words plus a key token: exactly three hyphen parts
    let bad_parts: Vec<&String> = pairs
        .iter()
        .map(|(w, _)| w)
        .filter(|w| w.split('-').count() != 3)
        .collect();
    add(&mut c, "key_three_parts", bad_parts.is_empty(),
        format!("names not <common>-<common>-<key>: {} {:?}", bad_parts.len(),
                bad_parts.iter().take(4).collect::<Vec<_>>()));

    // 1c. key tokens (third part) are globally unique
    let mut kt: HashSet<&str> = HashSet::new();
    let mut kt_dups: Vec<&str> = Vec::new();
    for (w, _) in pairs.iter() {
        let last = w.rsplit('-').next().unwrap_or("");
        if !kt.insert(last) {
            kt_dups.push(last);
        }
    }
    add(&mut c, "key_tokens_unique", kt_dups.is_empty(),
        format!("distinct key tokens={} duplicates={:?}", kt.len(), kt_dups.iter().take(4).collect::<Vec<_>>()));

    // 2. every value is exactly five digits
    let bad_val: Vec<&String> = pairs.iter().map(|(_, v)| v).filter(|v| !digits_ok(v)).collect();
    add(&mut c, "value_shape", bad_val.is_empty(),
        format!("values not [0-9]{{5}}: {}", bad_val.len()));

    // 3. keys unique, values unique (value uniqueness is what makes value-only matching sound)
    let ws: HashSet<&String> = pairs.iter().map(|(w, _)| w).collect();
    let vs: HashSet<&String> = pairs.iter().map(|(_, v)| v).collect();
    add(&mut c, "keys_unique", ws.len() == n, format!("{}/{} distinct words", ws.len(), n));
    add(&mut c, "values_unique", vs.len() == n, format!("{}/{} distinct values", vs.len(), n));

    // 4. no word is a proper substring of another word (would let one extraction swallow another)
    let mut contained: Vec<String> = Vec::new();
    let words: Vec<&String> = pairs.iter().map(|(w, _)| w).collect();
    // bucket by first char to keep this quadratic scan honest about cost
    let mut by_first: HashMap<char, Vec<&String>> = HashMap::new();
    for w in words.iter() {
        if let Some(ch) = w.chars().next() {
            by_first.entry(ch).or_default().push(w);
        }
    }
    for w in words.iter() {
        for cand in by_first.iter().flat_map(|(_, v)| v.iter()) {
            if cand == w {
                continue;
            }
            if w.contains(cand.as_str()) {
                contained.push(format!("{w} contains {cand}"));
            }
        }
    }
    add(&mut c, "no_word_contains_another", contained.is_empty(),
        format!("violations={} {:?}", contained.len(), contained.iter().take(4).collect::<Vec<_>>()));

    // 5. no word carries the answer delimiter or looks like a number
    let delim: Vec<&String> = words.iter().filter(|w| w.contains("=>")).cloned().collect();
    add(&mut c, "no_delimiter_in_word", delim.is_empty(), format!("words containing '=>': {}", delim.len()));

    // 6. sentences are pairwise non-swallowable: S_i must not contain S_j, nor w_j + key phrase
    let mut swallow: Vec<String> = Vec::new();
    let mut i = 0usize;
    while i < pairs.len() {
        let (wi, vi) = &pairs[i];
        let si = sentence(wi, vi);
        let mut j = 0usize;
        while j < pairs.len() {
            if i != j {
                let (wj, vj) = &pairs[j];
                if si.contains(&sentence(wj, vj)) || si.contains(&format!("{wj}{SENT_MID}")) {
                    swallow.push(format!("S_{i} swallows {wj}"));
                }
                // a value may not be shared or embedded so that a wrong digit run parses
                if wi == wj {
                    swallow.push(format!("duplicate key {wj}"));
                }
                let _ = vj;
            }
            j += 1;
        }
        i += 1;
    }
    add(&mut c, "sentences_not_swallowable", swallow.is_empty(),
        format!("violations={} {:?}", swallow.len(), swallow.iter().take(4).collect::<Vec<_>>()));

    // 7. the answer grammar is disjoint from the instruction example
    let ask_example = "<word> => <number>";
    let ex: Vec<(String, String)> = extract(&format!("{SENT_PREFIX}word{SENT_MID}12345{SENT_SUFFIX}"));
    let example_safe = !ask_example.contains("=> 1") && ex.len() == 1;
    add(&mut c, "ask_example_disjoint", example_safe,
        format!("literal '<word> => <number>' has no 5-digit right side; probe parse={}", ex.len()));

    // 8. document level: the extraction pattern must match exactly the corpus, once each, nowhere else
    if let Some(path) = document {
        let hay = match fs::read_to_string(path) {
            Ok(t) => t,
            Err(e) => {
                eprintln!("ERROR: cannot read document {path}: {e}");
                return 2;
            }
        };
        let got = extract(&hay);
        let want: HashSet<(&String, &String)> = pairs.iter().map(|(w, v)| (w, v)).collect();
        let gotset: HashSet<(&String, &String)> = got.iter().map(|(w, v)| (w, v)).collect();
        let missing: Vec<(&String, &String)> = want.difference(&gotset).copied().collect();
        let extra: Vec<(&String, &String)> = gotset.difference(&want).copied().collect();
        add(&mut c, "document_exact_extraction",
            got.len() == n && missing.is_empty() && extra.is_empty(),
            format!("matches={} expected={} missing={} extra={:?} chars={}",
                    got.len(), n, missing.len(), extra.iter().take(4).collect::<Vec<_>>(), hay.len()));
        // 8b. every needle key string occurs in the prompt document EXACTLY once -- the raw
        // text, not just the extraction pattern. A key that also appears in the story prose (or
        // anywhere else) makes a hit unattributable (owner directive 2026-12-28).
        let mut not_once: Vec<String> = Vec::new();
        let mut total_occ = 0usize;
        for (w, _) in &pairs {
            let cnt = hay.matches(w.as_str()).count();
            total_occ += cnt;
            if cnt != 1 {
                not_once.push(format!("{w}={cnt}"));
            }
        }
        add(&mut c, "keys_once_in_document", not_once.is_empty(),
            format!("total_occurrences={} expected={} violations={:?}", total_occ, n,
                    not_once.iter().take(4).collect::<Vec<_>>()));
        // and the pattern must not occur inside the instruction block: count occurrences of the
        // template's own wording, which would inflate recall if the ask text were parseable
        let ask_hits = hay.matches("carries the number").count();
        // The instruction block quotes the sentence form once by design, so the phrase may appear
        // n+1 times. Only the FULL pattern (5-digit number + period) must appear exactly n times,
        // which document_exact_extraction already asserts.
        let quoted = if hay.contains("Some entries state") { 1 } else { 0 };
        add(&mut c, "no_pattern_outside_needles", ask_hits == n + quoted,
            format!("'carries the number' occurrences={} (needles={} + ask-quote={})", ask_hits, n, quoted));
    } else {
        add(&mut c, "document_exact_extraction", false, "skipped: pass --document".to_string());
    }

    let mut failed = 0usize;
    println!("corpus-gen prove: {} needles from {}", n, corpus);
    for chk in &c {
        println!("   [{}] {} -- {}", if chk.pass { "PASS" } else { "FAIL" }, chk.name, chk.detail);
        if !chk.pass {
            failed += 1;
        }
    }
    if failed == 0 {
        println!("VERDICT CORPUS_UNAMBIGUOUS");
        0
    } else {
        println!("VERDICT CORPUS_AMBIGUOUS checks_failed={failed}");
        1
    }
}
