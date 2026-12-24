"""Exercise the raw comparison gate without loading any model."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


def report(path):
    return subprocess.run([sys.executable, ROOT / "scripts/report.py", path, "--check-full"],
                          capture_output=True, text=True)


class TestRawComparison(unittest.TestCase):
    def test_original_differences(self):
        result = report(ROOT / "results/raw")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Diverged on json/32, prose/48, long/48", result.stderr)

    def test_consistent(self):
        result = report(ROOT / "results/q4-consistent")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.count("match / match"), 14)

    def test_bf16_long(self):
        result = report(ROOT / "results/bf16-raw")
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(result.stderr.strip(), "Diverged on long/48")
        original = (ROOT / "results/bf16-raw/none.jsonl").read_text().splitlines()
        expected = next(r for r in map(json.loads, original) if r["case"] == "long")
        for mode in ("none", "draft-tidar", "draft-tidar-sf"):
            row = json.loads((ROOT / "results/bf16-consistent-long" / (mode + ".jsonl")).read_text())
            for key in ("case", "limit", "tokens", "stop_type", "truncated"):
                self.assertEqual(row[key], expected[key])
            self.assertEqual(row["timings"].get("draft_n", 0) > 0, mode != "none")

    def test_invalid_runs(self):
        with tempfile.TemporaryDirectory() as folder:
            for src in (ROOT / "results/q4-consistent").glob("*.jsonl"):
                (Path(folder) / src.name).write_bytes(src.read_bytes())
            path = Path(folder) / "draft-tidar.jsonl"
            lines = path.read_text().splitlines()
            for change, message in [
                ({"truncated": True}, "invalid completion"),
                ({"timings": {}}, "missing drafts"),
                ({"stop_type": "eos"}, "Diverged on sequence/32"),
            ]:
                with self.subTest(change=change):
                    first = json.loads(lines[0]) | change
                    path.write_text("\n".join([json.dumps(first), *lines[1:]]))
                    result = report(folder)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(message, result.stderr)
            path.write_text("\n".join(lines[:-1]))
            self.assertIn("full suite", report(folder).stderr)
