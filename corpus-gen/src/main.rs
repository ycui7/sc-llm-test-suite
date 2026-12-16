use std::collections::HashMap;
use std::fs;
use std::process::exit;

use corpus_gen::{common_lexicon, generate, lexicon_stats, prepare_text, stats, to_json, Config, Lex};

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
            "--real-frac" => cfg.real_frac = num(&val(&argv, i + 1, flag), flag),
            "--compound-frac" => cfg.compound_frac = num(&val(&argv, i + 1, flag), flag),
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
                     [--real-frac 0.875] [--compound-frac 0.5] [--interference-frac 0.10]\n  \
                     [--group-size 3] [--min-dist 3] [--min-len 5] [--max-len 10]\n  \
                     [--min-word-hits 20] [--max-word-hits 400] [--max-lexicon 6000] [--syllables 2]\n\
                     Needles are COMMON English words (or two-word combinations of them) for 7/8 of\n  \
                     the corpus; 1/8 may be invented codewords. Commonness is measured against the\n  \
                     same books that supply the filler prose. See AGENTS.md."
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

    let (real, inv, comp, grouped, uv) = stats(&needles);
    let groups = needles.iter().filter_map(|x| x.group).max().map_or(0, |m| m + 1);
    let (min_hits, max_hits) = needles
        .iter()
        .filter(|x| x.kind != "invented")
        .map(|x| x.hits_a)
        .fold((usize::MAX, 0usize), |(mn, mx), h| (mn.min(h), mx.max(h)));
    println!(
        "corpus-gen: books={} ({} B) lexicon={} | n={} real={} invented={} compounds={} singles={} grouped={} groups={} unique_values={}",
        books.len(), total_bytes, lex.len(), needles.len(), real, inv, comp,
        needles.iter().filter(|x| x.kind == "word").count(), grouped, groups, uv
    );
    println!(
        "  ratio real/invented = {:.4} / {:.4} (requested {:.4}) | needle word-frequency band: {}..{} occurrences",
        real as f64 / needles.len() as f64,
        inv as f64 / needles.len() as f64,
        cfg.real_frac,
        if min_hits == usize::MAX { 0 } else { min_hits },
        max_hits
    );
    if let Some(p) = &out {
        println!("  wrote {p}");
    }
}
