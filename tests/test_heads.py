import io
import struct
import unittest

from scripts.check_heads import inspect


def header(rank=256, block=16, heads=True, pad=()):
    def string(s):
        return struct.pack("<Q", len(s)) + s

    tensors = [(b"token_embd.weight", 2048)]
    if heads:
        tensors.extend([(b"tidar_output.weight", 2048), (b"markov_w1.weight", 256),
                        (b"markov_w2.weight", rank)])
    data = struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), 2)
    data += string(b"general.architecture") + struct.pack("<I", 8) + string(b"zaya1")
    data += string(b"zaya1.block_size") + struct.pack("<II", 4, block)
    for name, width in tensors:
        data += string(name) + struct.pack("<IQQ" + "Q" * len(pad) + "IQ", 2 + len(pad), width, 262147, *pad, 1, 0)
    return io.BytesIO(data)


class TestHeader(unittest.TestCase):
    def test_layout(self):
        self.assertTrue(inspect(header()))
        self.assertTrue(inspect(header(pad=(1, 1))))
        self.assertFalse(inspect(header(pad=(2, 1))))
        self.assertFalse(inspect(header(rank=128)))
        self.assertFalse(inspect(header(block=8)))
        self.assertFalse(inspect(header(heads=False)))

    def test_short_read(self):
        with self.assertRaises(ValueError):
            inspect(io.BytesIO(header().getvalue()[:-1]))
