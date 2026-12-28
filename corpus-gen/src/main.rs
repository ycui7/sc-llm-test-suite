use std::collections::HashMap;
use std::fs;
use std::process::exit;

use corpus_gen::{common_lexicon, generate, lexicon_stats, prepare_text, stats, to_json, Config, Lex};

mod prove;

fn val(argv: &[String], i: usize, flag: &str) -> String {
    match argv.get(i) {
        Some(s) => s.clone(),
        None => {
            eprintln!("ERROR: {flag} needs a value");
            exit(2);
        }
    }
}

fn num<T: std::str::FromStr>(s: &str, flag: &str) -> T
where
    T::Err: std::fmt::Display,
{
    match s.parse::<T>() {
        Ok(v) => v,
        Err(e) => {
            eprintln!("ERROR: bad {flag} value {s}: {e}");
            exit(2);
        }
    }
}

fn main() {
    // Subcommand: `corpus-gen prove --corpus FILE [--document FILE]` -- ambiguity proof, no generation.
    let probe: Vec<String> = std::env::args().skip(1).collect();
    if probe.first().map(|s| s.as_str()) == Some("prove") {
        let mut corpus: Option<String> = None;
        let mut doc: Option<String> = None;
        let mut k = 0usize;
        while k < probe.len() {
            match probe[k].as_str() {
                "--corpus" => corpus = probe.get(k + 1).cloned(),
                "--document" => doc = probe.get(k + 1).cloned(),
                _ => {}
            }
            k += 1;
        }
        match corpus {
            Some(c) => exit(prove::run(&c, doc.as_deref())),
            None => {
                eprintln!("ERROR: prove needs --corpus FILE [--document FILE]");
                exit(2);
            }
        }
    }

    let mut cfg = Config::default();
    let mut books: Vec<String> = Vec::new();
    let mut out: Option<String> = None;
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0usize;
    while i < argv.len() {
        let flag = argv[i].as_str();
        match flag {
            "--n" => cfg.n = num(&val(&argv, i + 1, flag), flag),
            "--seed" => cfg.seed = num(&val(&argv, i + 1, flag), flag),
            "--interference-frac" => cfg.interference_frac = num(&val(&argv, i + 1, flag), flag),
            "--group-size" => cfg.group_size = num(&val(&argv, i + 1, flag), flag),
            "--min-dist" => cfg.min_dist = num(&val(&argv, i + 1, flag), flag),
            "--min-len" => cfg.min_len = num(&val(&argv, i + 1, flag), flag),
            "--max-len" => cfg.max_len = num(&val(&argv, i + 1, flag), flag),
            "--min-word-hits" => cfg.min_word_hits = num(&val(&argv, i + 1, flag), flag),
            "--max-word-hits" => cfg.max_word_hits = num(&val(&argv, i + 1, flag), flag),
            "--max-lexicon" => cfg.max_lexicon = num(&val(&argv, i + 1, flag), flag),
            "--syllables" => cfg.syllables = num(&val(&argv, i + 1, flag), flag),
            "--books" => books.push(val(&argv, i + 1, flag)),
            "--out" => out = Some(val(&argv, i + 1, flag)),
            "-h" | "--help" => {
                println!(
                    "corpus-gen --books FILE [--books FILE ...] --n N --seed S --out FILE\n  \
                     [--interference-frac 0.10] [--group-size 3] [--min-dist 3]\n  \
                     [--min-len 5] [--max-len 10] [--min-word-hits 20] [--max-word-hits 400]\n  \
                     [--max-lexicon 6000] [--syllables 2]\n\
                     Every needle key is TWO COMMON English words plus a unique KEY token:\n  \
                     <common_a>-<common_b>-<key>. Single common-word keys are banned (a common word\n  \
                     recurs in the story prose -> unattributable hits). The key token is globally\n  \
                     unique, so keys are unique in the needle list and occur exactly once in the\n  \
                     prompt document (prove with: corpus-gen prove --corpus FILE --document FILE).\n  \
                     Commonness is measured against the same books that supply the filler prose.\n  \
                     See AGENTS.md."
                );
                exit(0);
            }
            other => {
                eprintln!("ERROR: unknown argument {other}");
                exit(2);
            }
        }
        i += 2;
    }

    if books.is_empty() {
        eprintln!("ERROR: at least one --books FILE is required (the commonness reference text)");
        exit(2);
    }

    // Merge surface statistics across all books: a word is common only if it is common overall.
    let mut merged: HashMap<String, Lex> = HashMap::new();
    let mut total_bytes = 0usize;
    for b in &books {
        let raw = match fs::read_to_string(b) {
            Ok(t) => t,
            Err(e) => {
                eprintln!("ERROR: cannot read book {b}: {e}");
                exit(1);
            }
        };
        // Measure commonness on exactly the text the harness puts in the haystack: Gutenberg
        // header/footer stripped and short paragraphs dropped. Otherwise the license block -- which
        // repeats 'copyright', 'terms', 'electronic' hundreds of times -- votes on which words are
        // "common English", while the model never reads that text at all.
        let text = prepare_text(&raw);
        total_bytes += text.len();
        for (k, v) in lexicon_stats(&text) {
            let e = merged
                .entry(k)
                .or_insert_with(|| Lex { word: v.word.clone(), lower: 0, cap: 0 });
            e.lower += v.lower;
            e.cap += v.cap;
        }
    }

    let lex = common_lexicon(&merged, &cfg);
    if lex.is_empty() {
        eprintln!(
            "ERROR: no words passed the commonness filter (min_word_hits={}, max_word_hits={}, \
             min_len={}, max_len={}); widen the band",
            cfg.min_word_hits, cfg.max_word_hits, cfg.min_len, cfg.max_len
        );
        exit(1);
    }

    let needles = match generate(&cfg, &lex) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("ERROR: {e}");
            exit(1);
        }
    };

    let json = to_json(&cfg, lex.len(), &needles);
    match &out {
        Some(p) => {
            if let Err(e) = fs::write(p, &json) {
                eprintln!("ERROR: cannot write {p}: {e}");
                exit(1);
            }
        }
        None => print!("{json}"),
    }

    let (total, triple, grouped, uw, uv) = stats(&needles);
    let groups = needles.iter().filter_map(|x| x.group).max().map_or(0, |m| m + 1);
    let (min_hits, max_hits) = needles
        .iter()
        .map(|x| x.hits_a.min(x.hits_b))
        .fold((usize::MAX, 0usize), |(mn, mx), h| (mn.min(h), mx.max(h)));
    println!(
        "corpus-gen: books={} ({} B) lexicon={} | n={} two-word-key={} grouped={} groups={} unique_words={} unique_values={}",
        books.len(), total_bytes, lex.len(), total, triple, grouped, groups, uw, uv
    );
    println!(
        "  key format = two-common-word+key | needle common-word frequency band (min element): {}..{} occurrences",
        if min_hits == usize::MAX { 0 } else { min_hits },
        max_hits
    );
    if let Some(p) = &out {
        println!("  wrote {p}");
    }
}
