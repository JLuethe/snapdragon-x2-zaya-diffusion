"""Compare all retained BF16 draft-head values with the upstream checkpoint."""
import json
from pathlib import Path
import struct
import sys

import numpy as np

sys.path.insert(0, str(Path("local/llama/gguf-py").resolve()))
import gguf

source = Path("models/source/draft-heads.safetensors")
with source.open("rb") as f:
    size, = struct.unpack("<Q", f.read(8))
    meta = json.loads(f.read(size))
reader = gguf.GGUFReader("models/ZAYA1.5-8B-Diffusion-TiDAR-BF16.gguf")
by_name = {t.name: t for t in reader.tensors}
vocab = len(reader.fields["tokenizer.ggml.tokens"].data)
for key, name in (
    ("diffusion_markov_head.w1", "markov_w1.weight"),
    ("diffusion_markov_head.w2", "markov_w2.weight"),
    ("diffusion_output_layer.weight", "tidar_output.weight"),
):
    info = meta[key]
    tensor = by_name[name]
    if info["dtype"] != "BF16" or tensor.tensor_type != gguf.GGMLQuantizationType.BF16:
        raise ValueError(f"Expected BF16 for {name}")
    raw = np.memmap(source, mode="r", dtype="<u2", shape=tuple(info["shape"]),
                    offset=8 + size + info["data_offsets"][0])
    expected = (raw.T if key.endswith(".w2") else raw)[:vocab]
    actual = tensor.data.view("<u2").reshape(tuple(reversed(tensor.shape)))
    if actual.shape != expected.shape:
        raise ValueError(f"Wrong dimensions for {name}")
    for start in range(0, vocab, 4096):
        if not np.array_equal(actual[start:start+4096], expected[start:start+4096]):
            raise ValueError(f"{name} differs in block starting at {start}")
    print(name, actual.shape, actual.size, "values matched")
