use std::collections::HashMap;
use std::fs;
use std::process::exit;

use corpus_gen::{english_pool, generate, stats, to_json, token_counts, Config};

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
            "--interference-frac" => cfg.interference_frac = num(&val(&argv, i + 1, flag), flag),
            "--group-size" => cfg.group_size = num(&val(&argv, i + 1, flag), flag),
            "--min-dist" => cfg.min_dist = num(&val(&argv, i + 1, flag), flag),
            "--min-len" => cfg.min_len = num(&val(&argv, i + 1, flag), flag),
            "--max-len" => cfg.max_len = num(&val(&argv, i + 1, flag), flag),
            "--max-filler-hits" => cfg.max_filler_hits = num(&val(&argv, i + 1, flag), flag),
            "--group-prefix" => cfg.group_prefix = num(&val(&argv, i + 1, flag), flag),
            "--syllables" => cfg.syllables = num(&val(&argv, i + 1, flag), flag),
            "--books" => books.push(val(&argv, i + 1, flag)),
            "--out" => out = Some(val(&argv, i + 1, flag)),
            "-h" | "--help" => {
                println!(
                    "corpus-gen --books FILE [--books FILE ...] --n N --seed S --out FILE\n  \
                     [--real-frac 0.875] [--interference-frac F] [--group-size G] [--min-dist D]\n  \
                     [--min-len 6] [--max-len 12] [--max-filler-hits 2] [--group-prefix 5]\n  \
                     [--syllables 2]\n\
                     7/8 of needles are real English words from the books' vocabulary; 1/8 may be\n  \
                     invented codewords. See AGENTS.md."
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
        eprintln!("ERROR: at least one --books FILE is required (real-word source; see AGENTS.md)");
        exit(2);
    }

    // Merge token counts across all books: a word is rare only if it is rare in the whole filler set.
    let mut counts: HashMap<String, usize> = HashMap::new();
    let mut total_bytes = 0usize;
    for b in &books {
        let text = match fs::read_to_string(b) {
            Ok(t) => t,
            Err(e) => {
                eprintln!("ERROR: cannot read book {b}: {e}");
                exit(1);
            }
        };
        total_bytes += text.len();
        for (w, c) in token_counts(&text) {
            *counts.entry(w).or_insert(0) += c;
        }
    }

    let pool = english_pool(&counts, cfg.min_len, cfg.max_len, cfg.max_filler_hits);
    let needles = match generate(&cfg, &pool) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("ERROR: {e}");
            exit(1);
        }
    };

    let json = to_json(&cfg, &needles);
    match &out {
        Some(p) => {
            if let Err(e) = fs::write(p, &json) {
                eprintln!("ERROR: cannot write {p}: {e}");
                exit(1);
            }
        }
        None => print!("{json}"),
    }

    let (real, inv, grouped, uv) = stats(&needles);
    let groups = needles.iter().filter_map(|x| x.group).max().map_or(0, |m| m + 1);
    let max_hits = needles.iter().map(|x| x.filler_hits).max().unwrap_or(0);
    println!(
        "corpus-gen: books={} ({} B) pool={} | n={} real={} invented={} grouped={} groups={} unique_values={} max_filler_hits={}",
        books.len(), total_bytes, pool.len(), needles.len(), real, inv, grouped, groups, uv, max_hits
    );
    println!(
        "  ratio real/invented = {:.4} / {:.4}  (requested {:.4})",
        real as f64 / needles.len() as f64,
        inv as f64 / needles.len() as f64,
        cfg.real_frac
    );
    if out.is_some() {
        println!("  wrote {out:?}");
    }
}
