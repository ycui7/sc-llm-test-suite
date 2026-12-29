import json
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "corpus-gen"))

import corpus_gen as cg  # noqa: E402


def long_para(word):
    s = []
    while sum(len(x) for x in s) < 1200:
        s.append(word)
        s.append(" of the sea and the wind and the ship ")
    return "".join(s)


def raw_book():
    s = []
    for _ in range(40):
        s.append("copyright terms electronic license agreement\n")
    s.append("*** START OF THE PROJECT GUTENBERG EBOOK 2701 ***\n\n")
    s.append(long_para("harbour"))
    s.append("\n\n")
    s.append("A short TOC line.\n\n")
    s.append(long_para("whale"))
    s.append("\n\n")
    s.append("*** END OF THE PROJECT GUTENBERG EBOOK 2701 ***\n")
    for _ in range(60):
        s.append("copyright terms electronic license agreement\n")
    return "".join(s)


COMMON = [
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
]


def fixture_text():
    lines = []
    for _ in range(25):
        lines.append(" ".join(COMMON) + " ")
        lines.append("the the the the ")      # stopword-level frequency
        lines.append("Ahab Ahab Ahab Ahab ")    # capitalized only -> proper noun
        lines.append("\n")
    lines.append("obtuse obtuse obtuse ")      # too rare to be a common needle
    return "".join(lines)


def cfg_small():
    return cg.Config(
        n=64, seed=7, interference_frac=0.15, group_size=3, min_dist=2,
        min_len=5, max_len=12, min_word_hits=10, max_word_hits=900,
        max_lexicon=5000,
    )


def fixture_lex():
    return cg.common_lexicon(cg.lexicon_stats(fixture_text()), cfg_small())


class BoilerplateTests(unittest.TestCase):
    def test_header_footer_and_cruft_are_stripped(self):
        out = cg.prepare_text(raw_book())
        self.assertNotIn("copyright", out)
        self.assertNotIn("electronic license", out)
        self.assertIn("harbour", out)
        self.assertIn("whale", out)
        self.assertNotIn("A short TOC line", out)

    def test_license_words_cannot_become_common_needles(self):
        cfg = cg.Config(min_word_hits=20, max_word_hits=900, min_len=5, max_len=10)
        stats = cg.lexicon_stats(cg.prepare_text(raw_book()))
        words = [l.word for l in cg.common_lexicon(stats, cfg)]
        self.assertNotIn("copyright", words)
        self.assertNotIn("electronic", words)
        self.assertNotIn("license", words)
        self.assertIn("harbour", words)

    def test_para_min_matches_the_harness_contract(self):
        self.assertEqual(cg.PARA_MIN, 200)


class GenerateTests(unittest.TestCase):
    def test_commonness_band_keeps_common_and_drops_stopword_rare_and_proper(self):
        stats = cg.lexicon_stats(fixture_text())
        words = [l.word for l in cg.common_lexicon(stats, cfg_small())]
        self.assertIn("harbour", words)
        self.assertNotIn("the", words)
        self.assertNotIn("obtuse", words)
        self.assertNotIn("ahab", words)

    def test_every_key_is_two_common_words_plus_a_unique_key(self):
        cfg = cfg_small()
        lex = fixture_lex()
        lexset = {l.word for l in lex}
        nd = cg.generate(cfg, lex)
        self.assertEqual(len(nd), 64)
        keys = set()
        pairs = set()
        words = set()
        for x in nd:
            self.assertEqual(x.kind, "two-word-key")
            parts = x.word.split("-")
            self.assertEqual(len(parts), 2, x.word)
            self.assertIn(parts[0], lexset)
            self.assertIn(parts[1], lexset)
            self.assertNotEqual(parts[0], parts[1])
            self.assertGreaterEqual(x.hits_a, cfg.min_word_hits)
            self.assertGreaterEqual(x.hits_b, cfg.min_word_hits)
            self.assertLessEqual(x.hits_a, cfg.max_word_hits)
            self.assertLessEqual(x.hits_b, cfg.max_word_hits)
            self.assertTrue(all("a" <= c <= "z" for c in parts[0]))
            self.assertTrue(all("a" <= c <= "z" for c in parts[1]))
            self.assertNotIn(x.word, pairs, f"duplicate pair: {x.word}")
            pairs.add(x.word)
            self.assertNotIn(x.word, words)
            words.add(x.word)
        values = [x.value for x in nd]
        self.assertEqual(len(set(values)), len(values))
        self.assertEqual(keys, set())
        self.assertEqual(sum(1 for x in nd if len(x.word.split("-")) == 1), 0)
        total, triple, grouped, uw, uv = cg.stats(nd)
        self.assertEqual((total, triple, uw, uv), (64, 64, 64, 64))
        self.assertGreater(grouped, 0)
        self.assertEqual(grouped % cfg.group_size, 0)

    def test_words_unique_values_unique_and_isolated_far_apart(self):
        lex = fixture_lex()
        nd = cg.generate(cfg_small(), lex)
        self.assertEqual(len({x.word for x in nd}), len(nd))
        self.assertTrue(all(10000 <= x.value < 100000 for x in nd))
        iso = [x for x in nd if x.group is None]
        for i, a in enumerate(iso):
            for b in iso[i + 1:]:
                self.assertGreaterEqual(cg.lev(a.word, b.word), cfg_small().min_dist,
                                        f"{a.word} vs {b.word}")

    def test_deterministic_and_rank_is_a_bijection(self):
        lex = fixture_lex()
        a = cg.generate(cfg_small(), lex)
        b = cg.generate(cfg_small(), lex)
        self.assertEqual([(x.word, x.value, x.rank) for x in a],
                         [(x.word, x.value, x.rank) for x in b])
        ranks = {x.rank for x in a}
        self.assertEqual(len(ranks), len(a))
        for x in a:
            self.assertGreaterEqual(x.pos, x.rank / len(a))
            self.assertLess(x.pos, (x.rank + 1) / len(a))

    def test_interference_siblings_share_first_word_and_do_not_clump(self):
        c = cfg_small()
        c.n = 60
        c.interference_frac = 0.3
        c.min_dist = 1
        lex = fixture_lex()
        nd = cg.generate(c, lex)
        grouped = [x for x in nd if x.group is not None]
        self.assertTrue(grouped)
        for gid in range(3):
            fam = [x for x in grouped if x.group == gid]
            if not fam:
                continue
            first = [x.word.split("-")[0] for x in fam]
            self.assertTrue(all(f == first[0] for f in first), first)
            r = sorted(x.rank for x in fam)
            if len(r) >= 2:
                self.assertTrue(all(r[i + 1] - r[i] > 1 for i in range(len(r) - 1)), r)
        by_rank = sorted(nd, key=lambda x: x.rank)
        head = by_rank[:len(by_rank) // 10]
        gg = sum(1 for x in head if x.group is not None) / len(head)
        allg = len(grouped) / len(nd)
        self.assertLess(abs(gg - allg), 0.4)

    def test_answer_grammar_cannot_be_matched_by_prose(self):
        nd = cg.generate(cfg_small(), fixture_lex())
        self.assertIn(" => ", cg.answer_line(nd[0]))
        for raw in ["numbers: 93810", "Archive: 44438", "harbour: 12345"]:
            self.assertNotIn(" => ", raw)

    def test_undersized_lexicon_errors_loudly(self):
        tiny = [cg.Lex("harbour", 50, 0)]
        with self.assertRaises(cg.LexiconTooSmall):
            cg.generate(cfg_small(), tiny)

    def test_group_size_below_two_is_rejected(self):
        c = cfg_small()
        c.group_size = 1
        with self.assertRaises(cg.GroupSize):
            cg.generate(c, fixture_lex())


class ProveTests(unittest.TestCase):
    def _corpus_and_doc(self, tmpdir):
        cfg = cfg_small()
        nd = cg.generate(cfg, fixture_lex())
        corpus = os.path.join(tmpdir, "corpus.json")
        with open(corpus, "w", encoding="utf-8") as f:
            f.write(cg.to_json(cfg, 0, nd))
        doc = os.path.join(tmpdir, "doc.txt")
        sentences = [cg._sentence(x.word, str(x.value).zfill(5)) for x in nd]
        ask = ("Instructions. Some entries state that the archive entry for "
               "<word> carries the number.")
        with open(doc, "w", encoding="utf-8") as f:
            f.write("\n".join([ask] + sentences + ["\n"]))
        return corpus, doc, nd

    def test_clean_corpus_and_document_pass_every_check(self):
        with tempfile.TemporaryDirectory() as d:
            corpus, doc, _ = self._corpus_and_doc(d)
            rc, lines = cg.prove(corpus, doc)
            self.assertEqual(rc, 0, "\n".join(lines))
            self.assertIn("VERDICT CORPUS_UNAMBIGUOUS", lines[-1])
            self.assertEqual(sum(1 for l in lines if "[PASS]" in l), 12)
            self.assertEqual(sum(1 for l in lines if "[FAIL]" in l), 0)

    def test_missing_needle_in_document_is_caught(self):
        with tempfile.TemporaryDirectory() as d:
            corpus, doc, nd = self._corpus_and_doc(d)
            with open(doc, encoding="utf-8") as f:
                text = f.read()
            text = text.replace(cg._sentence(nd[0].word, str(nd[0].value).zfill(5)), "")
            with open(doc, "w", encoding="utf-8") as f:
                f.write(text)
            rc, lines = cg.prove(corpus, doc)
            self.assertEqual(rc, 1)
            self.assertIn("VERDICT CORPUS_AMBIGUOUS", lines[-1])
            self.assertTrue(any("[FAIL] document_exact_extraction" in l for l in lines))

    def test_prove_without_document_fails_loudly(self):
        with tempfile.TemporaryDirectory() as d:
            corpus, _, _ = self._corpus_and_doc(d)
            rc, lines = cg.prove(corpus)
            self.assertEqual(rc, 1)
            self.assertTrue(any("skipped: pass --document" in l for l in lines))

    def test_word_shape_rejects_bad_tokens(self):
        self.assertTrue(cg.word_shape_ok("harbour-stone"))
        for bad in ["", "-a", "a-", "a--b", "A-b", "a b", "a_b", "harbour-stone-12345", "harbour-stone-abc", "harbour-stone-1234"]:
            self.assertFalse(cg.word_shape_ok(bad), bad)


class SeedTests(unittest.TestCase):
    def test_common_lexicon_is_seeded_and_repeatable(self):
        stats = cg.lexicon_stats(fixture_text())
        base = dict(n=64, seed=7, interference_frac=0.15, group_size=3,
                    min_dist=2, min_len=5, max_len=12, min_word_hits=10,
                    max_word_hits=900, max_lexicon=5000)
        a = [l.word for l in cg.common_lexicon(stats, cg.Config(**base))]
        b = [l.word for l in cg.common_lexicon(stats, cg.Config(**base))]
        self.assertEqual(a, b)
        c = [l.word for l in cg.common_lexicon(stats, cg.Config(**dict(base, seed=8)))]
        self.assertEqual(sorted(a), sorted(c))
        self.assertNotEqual(a, c)

    def test_seeded_out_path_embeds_seed(self):
        self.assertEqual(cg.seeded_out_path("/x/corpus-2048-common-key.json", 314159),
                         "/x/corpus-2048-common-key-s314159.json")
        self.assertEqual(cg.seeded_out_path("/x/a-s42.json", 42), "/x/a-s42.json")
        self.assertEqual(cg.seeded_out_path("/x/a", 9), "/x/a-s9")


if __name__ == "__main__":
    unittest.main()
