"""Check the TiDAR names required by llama.cpp PR 35031 in a GGUF v3 header."""
import argparse
import io
import struct
import urllib.request
from pathlib import Path

REV = "6f93f2b4b308c3337f4b2bd29a1c5627e3115c6a"
URL = ("https://huggingface.co/Zyphra/ZAYA1.5-8B-Diffusion-GGUF/resolve/"
       f"{REV}/Zaya1.5-8B-Diffusion-Q4_K_M.gguf")
LIMIT = 16 * 1024 * 1024
HEADS = {"tidar_output.weight", "markov_w1.weight", "markov_w2.weight"}


def inspect(stream, *, index=None):
    def read(n):
        if n > LIMIT or stream.tell() + n > LIMIT:
            raise ValueError("GGUF header exceeds 16 MiB")
        data = stream.read(n)
        if len(data) != n:
            raise ValueError("Incomplete GGUF header")
        return data

    def number(fmt="I"):
        return struct.unpack("<" + fmt, read(struct.calcsize("<" + fmt)))[0]

    def string():
        return read(number("Q")).decode()

    def value(kind):
        if kind == 8:
            return string()
        if kind == 9:
            subtype, count = number(), number("Q")
            for _ in range(count):
                value(subtype)
            return None
        return number("BbHhIif?xxQqd"[kind])

    if read(4) != b"GGUF" or number() != 3:
        raise ValueError("Expected little-endian GGUF v3")
    count, fields = number("Q"), number("Q")
    metadata = {}
    for _ in range(fields):
        key = string()
        metadata[key] = value(number())
    names = set()
    weights = {}
    for _ in range(count):
        name = string()
        names.add(name)
        dims = number()
        if not 1 <= dims <= 4:
            raise ValueError("Bad tensor dimension count")
        shape = tuple(number("Q") for _ in range(dims))
        # llama-quantize may pad a matrix with trailing singleton axes.
        while len(shape) > 2 and shape[-1] == 1:
            shape = shape[:-1]
        dtype = number()
        offset = number('Q')
        if index is not None:
            index[name] = (shape, dtype, offset)
        if name in HEADS or name == "token_embd.weight":
            weights[name] = (shape, dtype)
    if len(names) != count:
        raise ValueError("Duplicate tensor names")
    if index is not None:
        alignment = metadata.get('general.alignment', 32)
        start = (stream.tell()+alignment-1)//alignment*alignment
        for key, (shape, dtype, offset) in index.items():
            index[key] = shape, dtype, start+offset
    block = metadata.get("zaya1.block_size")
    arch = metadata.get("general.architecture")
    missing = sorted(HEADS - names)
    print(f"{arch=} tensors={count} {block=} {missing=}")
    for name, (shape, dtype) in sorted(weights.items()):
        print(f"{name} {shape} GGML type {dtype}")
    if arch != "zaya1" or block != 16 or missing or "token_embd.weight" not in weights:
        return False
    embedding = weights["token_embd.weight"][0]
    return (len(embedding) == 2 and embedding[0] == 2048 and embedding[1] > 0
            and weights["tidar_output.weight"][0] == embedding
            and all(weights[f"markov_w{i}.weight"][0] == (256, embedding[1]) for i in (1, 2)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", nargs="?", type=Path,
                        help="Local GGUF. Defaults to the pinned Zyphra Q4_K_M header.")
    args = parser.parse_args()
    if args.file:
        with args.file.open("rb") as stream:
            return inspect(stream)
    req = urllib.request.Request(URL, headers={"Range": f"bytes=0-{LIMIT - 1}"})
    with urllib.request.urlopen(req, timeout=30) as response:
        if response.status != 206 or not response.headers.get("Content-Range", "").startswith("bytes 0-"):
            raise ValueError("Expected a partial response starting at byte zero")
        return inspect(io.BytesIO(response.read(LIMIT)))


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
