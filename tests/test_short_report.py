import json
from pathlib import Path
import unittest

from scripts.npu.short_report import compare, fixture


class ShortChecks(unittest.TestCase):
    def test_requests(self):
        r = dict(case='json', prompt=31, limit=15, tokens=[1], stop='eos')
        self.assertEqual(compare([r], [r]), [])
        for change in (dict(stop='limit'), dict(tokens=[2])):
            self.assertEqual(compare([r], [dict(r, **change)]), ['json'])
        for other in ([], [dict(r, prompt=30)], [dict(r, limit=14)], [dict(r, case='python')]):
            with self.assertRaises(ValueError):
                compare([r], other)

    def test_device_evidence(self):
        expected = json.loads(Path('results/npu/short-checks.json').read_text())['fixture']
        log = 'matched 8 boundaries, 134 nodes, 2701696 bytes\n'
        log += ''.join(f'HTP0 profile-op {op}|sample|usec 1 cycles 10\n' * n
                       for op, n in expected['timed_events'].items())
        self.assertEqual(fixture(log), expected)
        for bad in (log.replace('cycles 10', 'cycles 0', 1), log.replace('HTP0', 'CPU', 1),
                    log.replace('matched', 'missing'), log + log):
            with self.assertRaises(ValueError):
                fixture(bad)
