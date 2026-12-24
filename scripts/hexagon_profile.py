"""Require timed TiDAR draft matrix products from HTP0 after server startup."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re

PROJECTION = re.compile(
    r"ggml-hex: HTP0 profile-op MUL_MAT\|tidar_output\.weight x [^|]+\|"
    r"[^|]* x 2048:(\d+) -> 262147:\1\|q8_0 x [^|]+\|[^|]+\|"
    r"([\w+-]+) [^|]*\|usec (\d+) cycles (\d+) "
)


def summarize(lines):
    ready = False
    kernels = Counter()
    widths = Counter()
    calls = []
    for line in lines:
        if "model loaded" in line and "server_run" in line:
            ready = True
        if not ready:
            continue
        match = PROJECTION.search(line)
        if match and int(match[4]) > 0:
            widths[match[1]] += 1
            kernels[match[2]] += 1
            calls.append(dict(usec=int(match[3]), cycles=int(match[4])))
    if not calls:
        raise ValueError("No timed HTP0 TiDAR projections after model load")
    return dict(tensor="tidar_output.weight", device="HTP0", kernels=dict(kernels),
                positions_per_call=dict(widths), calls=calls)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    args = parser.parse_args()
    with args.log.open(errors="replace") as log:
        print(json.dumps(summarize(log), indent=2))
