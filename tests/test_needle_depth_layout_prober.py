"""Unit tests for needle_depth_layout_prober."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path

from needle_depth_layout_prober import (
    CanaryNeedle,
    ProberError,
    evaluate_probe_responses,
    generate_probe_suite,
)
from needle_depth_layout_prober.cli import main as cli_main


class TestNeedleDepthLayoutProber(unittest.TestCase):
    def test_generates_stratified_placements_with_canary_present(self) -> None:
        haystack = " ".join(f"Sentence {i} describes baseline traffic." for i in range(20))
        needle = CanaryNeedle("k1", "Secret token is ORBIT-42.", "ORBIT-42")
        pls = generate_probe_suite(haystack, [needle], depth_percentiles=(0, 50, 100))
        self.assertEqual(len(pls), 3)
        self.assertTrue(pls[0].context_text.startswith("Secret token is ORBIT-42."))
        self.assertTrue(pls[2].context_text.endswith("Secret token is ORBIT-42."))
        self.assertAlmostEqual(pls[1].actual_depth_pct, 50.0, delta=5.0)

    def test_detects_u_curve_middle_vulnerability(self) -> None:
        haystack = "Alpha line. Beta line. Gamma line. Delta line."
        needle = CanaryNeedle("k1", "Key is MINT-77.", "MINT-77")
        pls = generate_probe_suite(haystack, [needle], depth_percentiles=(0, 50, 100))
        report = evaluate_probe_responses(
            pls,
            {"k1@p0": "MINT-77", "k1@p50": "unknown", "k1@p100": "MINT-77"},
        )
        self.assertTrue(report.middle_vulnerability_flag)
        self.assertAlmostEqual(report.edge_accuracy, 1.0)
        self.assertAlmostEqual(report.middle_accuracy, 0.0)
        self.assertAlmostEqual(report.u_curve_dip, 1.0)

    def test_flat_perfect_recall_has_zero_dip(self) -> None:
        haystack = "One. Two. Three. Four."
        pls = generate_probe_suite(haystack, [CanaryNeedle("n1", "Fact RED-9.", "RED-9")], depth_percentiles=(10, 50, 90))
        rep = evaluate_probe_responses(pls, {"n1@p10": "RED-9", "n1@p50": "RED-9", "n1@p90": "RED-9"})
        self.assertFalse(rep.middle_vulnerability_flag)
        self.assertAlmostEqual(rep.u_curve_dip, 0.0)
        self.assertAlmostEqual(rep.overall_recall, 1.0)

    def test_validation_errors(self) -> None:
        with self.assertRaises(ProberError):
            generate_probe_suite("   ", [CanaryNeedle("n1", "fact", "key")])
        with self.assertRaises(ProberError):
            generate_probe_suite("Hello world.", [CanaryNeedle("n1", "fact", "key")], depth_percentiles=(120,))
        with self.assertRaises(ProberError):
            evaluate_probe_responses([], {})

    def test_cli_demo_and_input(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["--demo"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertTrue(data["middle_vulnerability_flag"])

        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "probe.json"
            p.write_text(
                json.dumps({
                    "haystack_text": "Log A. Log B. Log C. Log D.",
                    "needles": [{"needle_id": "c1", "fact_text": "Code is PINE-11.", "answer_key": "PINE-11"}],
                    "depth_percentiles": [0, 50, 100],
                    "responses": {"c1@p0": "PINE-11", "c1@p50": "PINE-11", "c1@p100": "PINE-11"},
                }),
                encoding="utf-8",
            )
            out = io.StringIO()
            with redirect_stdout(out):
                rc2 = cli_main(["--input", str(p)])
            self.assertEqual(rc2, 0)
            parsed = json.loads(out.getvalue())
            self.assertAlmostEqual(parsed["overall_recall"], 1.0)

        err = io.StringIO()
        with redirect_stderr(err):
            rc3 = cli_main([])
        self.assertEqual(rc3, 1)


if __name__ == "__main__":
    unittest.main()
