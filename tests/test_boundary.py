import math
import struct
import unittest

from scripts.npu.boundary import decode, half
from scripts.npu.timeline import causal, same_slot, history_check


class BoundaryTests(unittest.TestCase):
    def test_tile_rounding_and_signed_scales(self):
        block = bytes([0xff]*128+[0xff]*64)+struct.pack('<16be', *([-63]*16), 0.000123)
        d, = struct.unpack_from('<e',block,208)
        original,tiled,rounded = zip(*decode(block))
        self.assertEqual(original,(31*(-63)*d,)*256)
        self.assertEqual(tiled,(31*half(-63*d),)*256)
        self.assertEqual(rounded,(half(tiled[0]),)*256)
        self.assertNotEqual(tiled,original)

    def test_rollback_slots(self):
        same_slot(b'aabbcc',2,b'ccaabb',0,2)
        for slot in (-1,0,1,3):
            with self.assertRaises(ValueError):
                same_slot(b'aabbcc',slot,b'ccaabb',0,2)

    def test_shift_and_repeated_projection(self):
        state={(pos,k):(1,1) for pos in range(29,40) for k in 'rs'}
        ids=[0]*39
        history_check(ids,state)
        for key in [(30,'r'),(38,'s')]:
            with self.assertRaises(ValueError):
                history_check(ids,{**state,key:(2,1)})

    def test_mask(self):
        raw = struct.pack('<256e',*([0]*39+[-math.inf]*217))
        causal(raw,39)
        for length in (38,40):
            with self.assertRaises(ValueError):
                causal(raw,length)
        with self.assertRaises(ValueError):
            causal(raw[:-2],39)
