#!/usr/bin/env python3
"""Miss-rate-over-context PNG plot (base-2 log x-axis; one curve per effort)."""
import json
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import plot_missrate_context as pm  # noqa: E402


class TestPlotMissrateContext(unittest.TestCase):
    def test_axis_contexts_fixed_8k_to_384k(self):
        self.assertEqual(pm.AXIS_CONTEXTS, [8, 16, 32, 64, 128, 192, 256, 384])

    def test_collect_series_parses_short_contexts(self):
        with tempfile.TemporaryDirectory() as d:
            for ctx, n in (("8k", 64), ("16k", 128)):
                p = os.path.join(d, f"m-{ctx}-high.json")
                with open(p, "w") as f:
                    json.dump({"arm": {"grade": {"strict_recall": n, "n_expected": n}}}, f)
            series = pm.collect_series(os.path.join(d, "m-*.json"))
            self.assertEqual(series["high"], [(8, 0.0, False), (16, 0.0, False)])

    def test_collect_series_parses_arm_json_and_empty_content(self):
        with tempfile.TemporaryDirectory() as d:
            p1 = os.path.join(d, "model-32k-high.json")
            with open(p1, "w") as f:
                json.dump({"arm": {"grade": {"strict_recall": 254, "n_expected": 256,
                                             "verdict": "FAIL"},
                                   "timing": {"total_s": 245.9}}}, f)
            p2 = os.path.join(d, "model-128k-medium.json")
            with open(p2, "w") as f:
                json.dump({"ok": False, "arm": {"fatal": "empty_content"}}, f)
            p3 = os.path.join(d, "model-128k-medium.raw.json")
            with open(p3, "w") as f:
                json.dump({"ignored": True}, f)
            series = pm.collect_series(os.path.join(d, "model-*.json"))
            self.assertEqual(sorted(series), ["high", "medium"])
            self.assertEqual(series["high"], [(32, 2 / 256 * 100.0, False)])
            self.assertEqual(series["medium"], [(128, 100.0, False)])

    def test_collect_series_accepts_extra_tag_before_effort(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "model-32k-b512-high.json")
            with open(p, "w") as f:
                json.dump({"arm": {"fatal": "truncated"}}, f)
            series = pm.collect_series(os.path.join(d, "model-*.json"))
            self.assertEqual(sorted(series), ["high"])
            self.assertEqual(series["high"], [(32, 100.0, False)])

    def test_collect_series_uses_truncated_grade_partial(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "model-32k-high.json")
            with open(p, "w") as f:
                json.dump({"arm": {"grade": {"strict_recall": 115,
                                             "n_expected": 256,
                                             "truncated": True}}}, f)
            series = pm.collect_series(os.path.join(d, "model-*.json"))
            self.assertEqual(series["high"],
                             [(32, (256 - 115) / 256 * 100.0, True)])

    def test_collect_series_falls_back_to_grade_json_without_aggregate(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "common-word-needle-384k.high.grade.json")
            with open(p, "w") as f:
                json.dump({"recall_content_only": 3071, "n_expected": 3072,
                           "verdict": "PASS", "finish_reason": "stop"}, f)
            p2 = os.path.join(d, "common-word-needle-384k.high.raw.json")
            with open(p2, "w") as f:
                json.dump({"object": "chat.completion"}, f)
            p3 = os.path.join(d, "common-word-needle-384k.pretest.high.grade.json")
            with open(p3, "w") as f:
                json.dump({"recall_content_only": 256, "n_expected": 256}, f)
            series = pm.collect_series(os.path.join(d, "*.json"))
            self.assertEqual(list(series), ["high"])
            self.assertEqual(series["high"], [(384, (3072 - 3071) / 3072 * 100.0, False)])

    def test_collect_speed_falls_back_to_grade_json_timing(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "common-word-needle-384k.high.grade.json")
            with open(p, "w") as f:
                json.dump({"timing": {"pp_tps": 2286.7, "pp_tps_uncached": 2286.7,
                                      "tg_tps": 60.62, "cached_tokens": 9,
                                      "prompt_tokens": 384089}}, f)
            speeds = pm.collect_speed(os.path.join(d, "*.json"))
            self.assertEqual(speeds[384]["effort"], "high")
            self.assertAlmostEqual(speeds[384]["pp"], 2286.7)
            self.assertAlmostEqual(speeds[384]["tg"], 60.62)

    def test_miss_rate_curve_points_sorted_by_context(self):
        with tempfile.TemporaryDirectory() as d:
            for ctx, rec in (("128k", 992), ("32k", 256)):
                p = os.path.join(d, f"m-{ctx}-xhigh.json")
                n = 1024 if ctx == "128k" else 256
                with open(p, "w") as f:
                    json.dump({"arm": {"grade": {"strict_recall": rec, "n_expected": n}}}, f)
            series = pm.collect_series(os.path.join(d, "m-*.json"))
            self.assertEqual([x[0] for x in series["xhigh"]], [32, 128])

    def test_collect_speed_prefers_cold_prefill_arm(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "m-384k.json")
            with open(p, "w") as f:
                json.dump({"arms": [
                    {"effort": "high", "timing": {"pp_tps": 2000032.6,
                                                  "pp_tps_uncached": 10.4,
                                                  "tg_tps": 73.25,
                                                  "cached_tokens": 384778,
                                                  "prompt_tokens": 384780}},
                    {"effort": "max", "timing": {"pp_tps": 6251.7,
                                                 "pp_tps_uncached": 6251.7,
                                                 "tg_tps": 70.57,
                                                 "cached_tokens": 1,
                                                 "prompt_tokens": 384780}},
                ]}, f)
            speeds = pm.collect_speed(os.path.join(d, "m-*.json"))
            self.assertEqual(speeds[384]["effort"], "max")
            self.assertAlmostEqual(speeds[384]["pp"], 6251.7)
            self.assertAlmostEqual(speeds[384]["tg"], 70.57)

    def test_collect_speed_single_arm_json(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "m-32k-high.json")
            with open(p, "w") as f:
                json.dump({"arm": {"timing": {"pp_tps": 3000.0,
                                              "tg_tps": 80.0,
                                              "cached_tokens": 1}}}, f)
            speeds = pm.collect_speed(os.path.join(d, "m-*.json"))
            self.assertEqual(speeds[32]["effort"], "high")
            self.assertAlmostEqual(speeds[32]["pp"], 3000.0)
            self.assertAlmostEqual(speeds[32]["tg"], 80.0)

    def test_collect_corpora_reads_field_and_named_test_map(self):
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "a-32k-high.json"), "w") as f:
                json.dump({"corpus": "corpus-a.json", "arm": {}}, f)
            with open(os.path.join(d, "b-128k-high.json"), "w") as f:
                json.dump({"test": "common-word-needle-128k", "arm": {}}, f)
            corpora = pm.collect_corpora(os.path.join(d, "*.json"))
            self.assertIn("corpus-a.json", corpora)
            self.assertIn("corpus-1024-common-key-128k-s128.json", corpora)

    def test_meta_lines_carry_engine_and_serving_provenance(self):
        meta = {"engine_name": "vLLM 0.36.0rc1.dev715",
                "engine_source": "https://github.com/vllm-project/vllm",
                "engine_commit": "478fca96c",
                "gpu_type": "NVIDIA GB10", "gpu_vram": "100805 MiB unified",
                "driver": "620.73.04", "cuda": "13.0"}
        lines = pm.meta_lines(meta)
        self.assertEqual(len(lines), 2)
        self.assertEqual(lines[0],
                         "Engine: vLLM 0.36.0rc1.dev715 · source: "
                         "https://github.com/vllm-project/vllm · release commit: 478fca96c")
        self.assertEqual(lines[1],
                         "Serving: NVIDIA GB10 · VRAM: 100805 MiB unified · "
                         "driver: 620.73.04 · CUDA 13.0")

    def test_meta_lines_support_rocm_oneapi_and_explicit_missing(self):
        lines = pm.meta_lines({"rocm": "7.0.2"})
        self.assertIn("ROCm 7.0.2", lines[1])
        self.assertNotIn("CUDA ", lines[1])
        self.assertIn("Engine: not recorded", lines[0])
        lines2 = pm.meta_lines({"oneapi": "2026.0"})
        self.assertIn("oneAPI 2026.0", lines2[1])
        lines3 = pm.meta_lines({})
        self.assertEqual(lines3[0],
                         "Engine: not recorded · source: not recorded · "
                         "release commit: not recorded")
        self.assertIn("VRAM: not recorded", lines3[1])
        self.assertIn("CUDA/ROCm/oneAPI: not recorded", lines3[1])

    def test_series_points_omits_contexts_that_did_not_run(self):
        series = {"high": [(32, 0.0, False)]}
        self.assertEqual(pm.series_points(series, "high"),
                         [(32, 0.0, False)])

    def test_series_points_keeps_run_without_result_at_100_percent(self):
        series = {"high": [(32, 0.0, False), (128, 100.0, False)]}
        self.assertEqual(pm.series_points(series, "high"),
                         [(32, 0.0, False), (128, 100.0, False)])

    def test_collect_series_marks_ladder_instrument_run_as_100_miss(self):
        with tempfile.TemporaryDirectory() as d:
            ladder = {"effort_list": "high", "runs": [
                {"label": "64K", "verdict": "INSTRUMENT", "instrument": True,
                 "result_json": os.path.join(d, "missing.json"),
                 "instrument_error": "no result json written"}]}
            with open(os.path.join(d, "ladder.json"), "w") as f:
                json.dump(ladder, f)
            series = pm.collect_series(os.path.join(d, "*.json"))
            self.assertEqual(series["high"], [(64, 100.0, False)])

    def test_collect_series_omits_ladder_rungs_that_did_not_run(self):
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "quick-needle-8k.json"), "w") as f:
                json.dump({"levels": {"high": {"recall": 64, "n_expected": 64,
                                               "verdict": "PASS"}}}, f)
            ladder = {"runs": [{"label": "8K", "verdict": "PASS",
                                "result_json": os.path.join(d, "quick-needle-8k.json")}]}
            with open(os.path.join(d, "ladder.json"), "w") as f:
                json.dump(ladder, f)
            series = pm.collect_series(os.path.join(d, "*.json"))
            self.assertEqual(pm.series_points(series, "high"), [(8, 0.0, False)])

    def test_plot_note_marks_not_run_as_omitted_not_na(self):
        self.assertNotIn("NA (", pm.PLOT_NOTE)
        self.assertIn("not run", pm.PLOT_NOTE.lower())
        self.assertIn("omitted", pm.PLOT_NOTE.lower())

    def test_plot_results_dir_emits_png_for_full_run(self):
        try:
            import PIL  # noqa: F401
        except ImportError:
            self.skipTest("Pillow not installed")
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "quick-needle-32k.json"), "w") as f:
                json.dump({"levels": {"medium": {"recall": 256, "n_expected": 256,
                                                 "verdict": "PASS"}},
                           "arms": [{"effort": "medium", "timing": {"total_s": 100.0}}]}, f)
            with open(os.path.join(d, "quick-needle-64k.json"), "w") as f:
                json.dump({"levels": {"medium": {"recall": 511, "n_expected": 512,
                                                 "verdict": "FAIL"}},
                           "arms": [{"effort": "medium", "timing": {"total_s": 200.0}}]}, f)
            out = os.path.join(d, "missrate.png")
            pm.plot_results_dir(d, out, "test model")
            self.assertTrue(os.path.exists(out))
            self.assertGreater(os.path.getsize(out), 1000)
            # meta.json sidecar is picked up automatically
            with open(os.path.join(d, "meta.json"), "w") as f:
                json.dump({"engine_name": "FLARE 0.7.11", "engine_commit": "bf94837e48ac",
                           "gpu_type": "GB10", "driver": "620.73.04", "cuda": "13.0"}, f)
            out2 = os.path.join(d, "missrate-meta.png")
            pm.plot_results_dir(d, out2, "test model")
            self.assertTrue(os.path.exists(out2))
            self.assertGreater(os.path.getsize(out2), 1000)


if __name__ == "__main__":
    unittest.main()
