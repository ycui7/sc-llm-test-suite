#!/usr/bin/env python3
"""Build the fleet benchy tg corpus: permissively-licensed real code,
deterministic (pinned tags / vendored bytes), one concatenated text file.

Standing directive (user 2026-11-27): llama-benchy tg must bench on a CODE
corpus, not its default Sherlock Holmes prose — spec-decode acceptance on
synthetic/prose prompts understates code/JSON speed (glm53f-exl3 campaign:
benchy tg c1 32.6 vs kit code number 56.6).

This corpus lives IN the sc-llm-test-suite repo (bench-corpus/) so every host
and every rerun measures the same bytes. Sources are pinned to release tags;
the two non-pinnable live JSON Schema endpoints are vendored under
vendored/ and their sha256 is recorded in the manifest.

Serve with: python3 -m http.server 8078 --bind 0.0.0.0 --directory \
    ~/workspace/sc-llm-test-suite/bench-corpus
Usage:  llama-benchy ... --book-url http://127.0.0.1:8078/code-corpus.txt

Usage:
    python3 build_corpus.py            # rebuild + write manifest
    python3 build_corpus.py --verify   # offline hash check against pinned sha
"""
import argparse
import hashlib
import json
import pathlib
import sys
import time
import urllib.request

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE / "code-corpus.txt"
MANIFEST = HERE / "code-corpus.manifest.json"
EXPECTED_SHA256 = "738f8f459f71030df2260438f4e11d40ecabee2608d535e2c4d29e1b7a2fb571"

# (source, license) — URLs pinned to release tags for reproducibility;
# vendored/ paths are checked-in copies of otherwise non-pinnable endpoints.
FILES = [
    ("https://raw.githubusercontent.com/DaveGamble/cJSON/v1.7.18/cJSON.c", "MIT"),
    ("https://raw.githubusercontent.com/DaveGamble/cJSON/v1.7.18/cJSON.h", "MIT"),
    ("https://raw.githubusercontent.com/redis/redis/7.2.5/src/sds.c", "BSD-3"),
    ("https://raw.githubusercontent.com/redis/redis/7.2.5/src/dict.c", "BSD-3"),
    ("https://raw.githubusercontent.com/redis/redis/7.2.5/src/t_string.c", "BSD-3"),
    ("https://raw.githubusercontent.com/libuv/libuv/v1.48.0/src/unix/core.c", "MIT/Apache"),
    ("https://raw.githubusercontent.com/libuv/libuv/v1.48.0/src/inet.c", "MIT/Apache"),
    ("https://raw.githubusercontent.com/libuv/libuv/v1.48.0/src/unix/stream.c", "MIT/Apache"),
    ("https://raw.githubusercontent.com/python/cpython/v3.12.7/Lib/argparse.py", "PSF"),
    ("https://raw.githubusercontent.com/python/cpython/v3.12.7/Lib/json/decoder.py", "PSF"),
    ("https://raw.githubusercontent.com/python/cpython/v3.12.7/Lib/functools.py", "PSF"),
    ("https://raw.githubusercontent.com/serde-rs/serde/v1.0.203/serde/src/lib.rs", "MIT"),
    ("https://raw.githubusercontent.com/tokio-rs/tokio/tokio-1.38.0/tokio/src/runtime/scheduler/multi_thread/queue.rs", "MIT"),
    # JSON-heavy content (structured-output continuations)
    ("vendored/json-schema-2020-12-schema.json", "JSON Schema meta"),
    ("vendored/json-schema-2020-12-meta-data.json", "JSON Schema meta"),
    ("https://raw.githubusercontent.com/microsoft/vscode/1.90.0/package.json", "MIT"),
    ("https://raw.githubusercontent.com/microsoft/TypeScript/v5.5.3/src/compiler/parser.ts", "Apache"),
    ("https://raw.githubusercontent.com/google/go-cmp/v0.6.0/cmp/compare.go", "BSD-3"),
]
RETRIES = 5


def mirror_url(src):
    """jsDelivr mirror of a pinned raw.githubusercontent URL (same tag bytes).

    raw.githubusercontent.com answer 503 'Backend.max_conn reached' under load;
    the mirror serves the identical pinned-tag file. Any drift is caught by the
    final EXPECTED_SHA256 check.
    """
    prefix = "https://raw.githubusercontent.com/"
    if not src.startswith(prefix):
        return None
    owner, repo, ref, *path = src[len(prefix):].split("/")
    return f"https://cdn.jsdelivr.net/gh/{owner}/{repo}@{ref}/" + "/".join(path)


def read_source(src):
    """Return (text, raw_bytes) for a pinned URL or vendored file."""
    if src.startswith("vendored/"):
        raw = (HERE / src).read_bytes()
    else:
        candidates = [src]
        m = mirror_url(src)
        if m:
            candidates.append(m)
        raw = None
        last = None
        for attempt in range(1, RETRIES + 1):
            for url in candidates:
                try:
                    with urllib.request.urlopen(url, timeout=60) as r:
                        raw = r.read()
                    break
                except Exception as e:  # 503/429/network — retry with backoff
                    last = e
                    print(f"retry {attempt}/{RETRIES} {url}: {e}", file=sys.stderr)
            if raw is not None:
                break
            time.sleep(2 * attempt)
        if raw is None:
            raise SystemExit(f"FAIL {src}: {last}")
    # Legacy bytes: EXPECTED_SHA256 was pinned from a corpus assembled with
    # latin-1 decoding of the same pinned bytes. Decoding utf-8 (the "correct"
    # reading of two non-ASCII comment lines in functools.py / go-cmp) changes
    # the sha, so latin-1 is kept to stay byte-identical to every prior fleet
    # benchy run. The final sha check catches any source drift.
    return raw.decode("latin-1"), raw


def build():
    parts, entries = [], []
    for src, lic in FILES:
        txt, raw = read_source(src)
        parts.append(txt.rstrip() + "\n\n")
        entries.append(
            {"source": src, "license": lic, "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
        )
        print(f"ok  {len(txt):>8}  {src}")
    body = "".join(parts)
    OUT.write_text(body)
    digest = hashlib.sha256(OUT.read_bytes()).hexdigest()
    manifest = {
        "file": OUT.name,
        "bytes": OUT.stat().st_size,
        "sha256": digest,
        "expected_sha256": EXPECTED_SHA256,
        "sources": entries,
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"wrote {OUT} ({len(body)} chars, manifest {MANIFEST.name}) sha256={digest}")
    ok = digest == EXPECTED_SHA256
    print(f"VERIFY {'OK' if ok else 'FAIL'} expected={EXPECTED_SHA256}")
    return 0 if ok else 1


def verify():
    if not OUT.is_file():
        raise SystemExit(f"FAIL missing corpus: {OUT}")
    d = hashlib.sha256(OUT.read_bytes()).hexdigest()
    ok = d == EXPECTED_SHA256
    print(f"VERIFY {'OK' if ok else 'FAIL'} sha256={d} expected={EXPECTED_SHA256} bytes={OUT.stat().st_size}")
    return 0 if ok else 1


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify", action="store_true", help="offline hash check of the committed corpus")
    args = p.parse_args()
    sys.exit(verify() if args.verify else build())


if __name__ == "__main__":
    main()
