import unittest

from scripts.hexagon_profile import summarize


class TestHexagonProfile(unittest.TestCase):
    ready = "I srv server_run_i: model loaded"
    op = ("D ggml-hex: HTP0 profile-op MUL_MAT|tidar_output.weight x HTP0#leaf_1#0 -> node_0"
          "|2048:262147 x 2048:7 -> 262147:7|q8_0 x f32 -> f16|34:2176 x 4:8192 -> 2:524294"
          "|hmx-w8a8 nhvx 8 vtcm 7241728|usec 12293 cycles 25964597 start 3329159624 mhz 2112.1")

    def test_actual_work(self):
        data = summarize([self.op, self.ready, self.op, self.op])
        self.assertEqual(data["kernels"], {"hmx-w8a8": 2})
        self.assertEqual(data["positions_per_call"], {"7": 2})
        self.assertEqual(data["calls"][0]["cycles"], 25964597)

    def test_rejects_listing_warmup_and_unrelated_ops(self):
        for lines in [["HTP0: Hexagon"], [self.op, self.ready],
                      [self.ready, self.op.replace("cycles 25964597", "cycles 0")],
                      [self.ready, self.op.replace("tidar_output", "token_embd")],
                      [self.ready, self.op.replace("HTP0", "CPU")]]:
            with self.subTest(lines=lines), self.assertRaises(ValueError):
                summarize(lines)


class TestSavedRuns(unittest.TestCase):
    def test_token_and_stop_agreement(self):
        import json
        from pathlib import Path

        root = Path(__file__).resolve().parents[1] / "results"

        def rows(folder, mode):
            path = root / folder / (mode + ".jsonl")
            return list(map(json.loads, path.read_text().splitlines()))

        def key(row):
            return row["case"], row["limit"], row["tokens"], row["stop_type"]

        for cpu, hybrid, count in [("chat", "hexagon-chat", 3),
                                   ("q4-consistent", "hexagon-consistent", 14)]:
            expected = [key(row) for row in rows(cpu, "none")]
            self.assertEqual(len(expected), count)
            for mode in ("none", "draft-tidar", "draft-tidar-sf"):
                run = rows(hybrid, mode)
                self.assertEqual([key(row) for row in run], expected)
                drafts = sum(row["timings"].get("draft_n_accepted", 0) for row in run)
                self.assertEqual(drafts > 0, mode != "none")
