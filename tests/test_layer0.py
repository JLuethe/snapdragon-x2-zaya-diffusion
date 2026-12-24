import json
import tempfile
import unittest
from pathlib import Path
from scripts.npu.layer0_report import D, cancellation, error, floats, grid_errors, profile


class LayerZero(unittest.TestCase):
    def test_activation_grid(self):
        x=([0.0]*256+[127.,-127.,-0.5,1.5]+[0.0]*252)*4
        expected=([0.0]*256+[127.,-127.,0.,2.]+[0.0]*252)*4
        self.assertEqual(len(x),D)
        self.assertEqual(grid_errors(x,expected),dict(max_abs=0.,code_differences=0))
        expected[0]=1.
        self.assertEqual(grid_errors(x,expected)['code_differences'],1)

    def test_accumulation_patterns(self):
        exact=[(2046 if r<128 else 2045.5)*2**(-10-r%5) for r in range(256)]*8
        first,second=cancellation(exact)
        self.assertEqual(first['matches_half'],1024)
        self.assertEqual(second['matches_half'],0)
        self.assertEqual(second['exact'],1024)

    def test_reject_bad_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            path=folder/'run.log'
            batch='HTP0 profile-op OPBATCH|x|x|x|x|----|usec 1 cycles 9\n'
            op='HTP0 profile-op MUL_MAT|x|x|x|x|hmx-tiled nhvx 8|usec 1 cycles 10\n'
            end='layer-zero replay complete\nSampled peak'
            path.write_text(batch+op+end)
            self.assertEqual(profile(folder,'sum_hmx')['matmul'],{'hmx-tiled':1})
            for bad in (op+end,batch+op+op+end,batch+op,batch+op.replace('10','0')+end,
                        batch+op.replace('hmx','hvx')+end,batch+op.replace('HTP0','CPU')+end):
                path.write_text(bad)
                with self.assertRaises(ValueError):
                    profile(folder,'sum_hmx')
            (folder/'v.bin').write_bytes(bytes.fromhex('0000c07f'))
            with self.assertRaises(ValueError):
                floats(folder,'v',1)
            with self.assertRaises(ValueError):
                error([1],[1,2])

    def test_recorded_local_controls(self):
        data=json.loads(Path('results/npu/layer0.json').read_text())
        self.assertEqual(len(data['stages']),24)
        for key,metrics in data['stages'].items():
            if key.startswith('full'):
                self.assertEqual(metrics['max_abs'],0)
        for role in 'qkv':
            self.assertEqual(data['grid'][role]['code_differences'],0)
            for mode in ('pipeline','sf','held','held_sf'):
                self.assertLess(data['pipeline'][mode][role]['rel_l2'],1e-6)
