import unittest

from scripts.npu.packing import trace, validate


class PackingTests(unittest.TestCase):
    def test_recorded_order(self):
        log=['create_tensor: loading tensor '+n for n in ('a','b','a','absent')]
        log+=['HTP0 allocated buffer: base x size 2097152 fd 2 pinned 0',
              'HTP0 init-tensor b : base x','HTP0 init-tensor a : base x','HTP0 model buffer size']
        self.assertEqual(trace(log),(['a','b'],[2097152]))
        for bad in (log[:-1],log[1:3]+log[4:5],log[:4]+[log[5]]+log[4:]):
            with self.assertRaises(ValueError):
                trace(bad)

    def test_exact_selection(self):
        out=''.join(f'blk.0.attn_{role}.weight\n' for role in 'qkv')+'3 2097152'
        self.assertEqual(validate(out,1,[2097152]),(3,[2097152]))
        for bad in (out.replace('blk.0','blk.1',1),out.replace('_k','_q'),
                    out.replace('2097152','2097153')):
            with self.assertRaises(ValueError):
                validate(bad,1)
        with self.assertRaises(ValueError):
            validate(out,1,[4194304])
