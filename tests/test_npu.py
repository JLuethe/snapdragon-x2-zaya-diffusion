"""Offline regression checks. No device, user logs or external SDK required."""
import csv
import json
from pathlib import Path
import tempfile
import unittest

from scripts.npu.evidence import LAYERS, MODES, trace

BASE=Path(__file__).resolve().parents[1]/'results/npu'


def table(name):
    with (BASE/name).open() as f:
        return list(csv.DictReader(f))


class NpuEvidence(unittest.TestCase):
    def test_setup_detection(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)
            for width,expected in ((2,0),(8,1)):
                (path/'ops.tsv').write_text(
                    f'N\t1\t0\t0\tCPU\t1\tGET_ROWS\tembd\tf32\t2048,{width},1,1\n'
                    'N\t2\t0\t0\tHTP0\t1\tMUL_MAT\tresult\n'
                    'S\t2\t0\tHTP0\t40\t1\t2\t3\n')
                counts,_=trace(path)
                self.assertEqual(counts['CPU'],expected)
                self.assertEqual(counts['HTP0'],1)
                self.assertEqual(counts['logical_bytes'],40)

    def test_profiles(self):
        data=json.loads((BASE/'profiles.json').read_text())
        layers=table('layers.csv')
        for key in ['queue-'+m for m in MODES]+['expert-probe']:
            d=data[key]
            self.assertEqual(d['scheduler'].get('CPU',0),0)
            self.assertEqual(d['device']['backend_samples'],9)
            self.assertEqual(d['tokens'],[108,11634,5484,236764,32858,532,15943,236764,1441])
            observed=[r for r in layers if r['trial']==key]
            self.assertEqual({int(r['layer']) for r in observed},set(range(40)))
            for row in observed:
                self.assertTrue(all(int(row[k])>0 for k in LAYERS))
            if key!='expert-probe':
                self.assertEqual(d['device']['write'],d['device']['read'])
            if key!='queue-none':
                for op in ('CUMSUM','tidar_output_MUL_MAT','markov_w1_GET_ROWS','markov_w2_GET_ROWS'):
                    self.assertGreater(d['device'][op],0)
        for n in (4,10,20,40):
            d=data[f'scale-{n}']
            self.assertEqual(d['device']['complete_weight_sets'],n)
            self.assertEqual(d['tokens'],[108,11634])
        self.assertEqual(data['scale-40']['scheduler']['CPU'],4)
        self.assertEqual(data['res-draft-tidar']['scheduler']['CPU'],1280)

    def test_accuracy_controls(self):
        for r in json.loads((BASE/'widths.json').read_text()).values():
            self.assertEqual(r['cpu'],r['block'])
        for policy in ('auto','fp16'):
            records=table(policy+'.csv')
            self.assertEqual(len(records),202)
            self.assertTrue(all(int(r['nonfinite'])==0 for r in records))
            v=next(r for r in records if r['graph']=='2' and r['name']=='cca_v_raw-39')
            if policy=='fp16':
                self.assertLess(float(v['rel_l2']),.005)
            else:
                self.assertGreater(float(v['rel_l2']),.3)

    def test_short_reference(self):
        samples=json.loads((BASE/'samples.json').read_text())
        ref={r['case']:r['tokens'] for r in samples['cpu4']}
        for record in table('benchmarks.csv'):
            trial=samples[record['trial']]
            self.assertEqual(len(trial),int(record['requests']))
            self.assertEqual(sum(r['tokens']==ref[r['case']] for r in trial),int(record['matches']))
            self.assertTrue(all(r['timing']['cache_n']==0 for r in trial))
