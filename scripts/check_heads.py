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


def inspect(stream):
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
    for _ in range(count):
        names.add(string())
        read(8 * number() + 12)  # dimensions, type and offset
    if len(names) != count:
        raise ValueError("Duplicate tensor names")
    block = metadata.get("zaya1.block_size")
    arch = metadata.get("general.architecture")
    missing = sorted(HEADS - names)
    print(f"{arch=} tensors={count} {block=} {missing=}")
    return arch == "zaya1" and type(block) is int and 2 <= block <= 256 and not missing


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
