"""Build the forced prefixes from the original Q4_K_M comparison."""
import json
from pathlib import Path
from compare import CASES


def load(mode):
    path = Path("results/raw") / (mode + ".jsonl")
    return {r["case"]: r["tokens"] for r in map(json.loads, path.read_text().splitlines())}


a, b = load("none"), load("draft-tidar")
for key in ("json", "prose", "long"):
    i = next(j for j, pair in enumerate(zip(a[key], b[key])) if pair[0] != pair[1])
    text = CASES[key]
    print(key, len(text.encode()), i+1, b[key][i], *a[key][:16])
    print(text)
