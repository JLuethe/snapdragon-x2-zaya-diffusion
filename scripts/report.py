"""Summarize matched runs from compare.py and flag the first different token."""
import argparse
import json
from pathlib import Path

from compare import MODES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    runs = []
    for mode in MODES:
        lines = (args.directory / f"{mode}.jsonl").read_text().splitlines()
        if not lines:
            raise ValueError(f"Empty run for {mode}")
        runs.append([json.loads(line) for line in lines])
    print("| Prompt | Limit | Ordinary | Two-forward | Single-forward | First difference (two / single) |")
    print("| --- | ---: | ---: | ---: | ---: | --- |")
    for rows in zip(*runs, strict=True):
        a = rows[0]
        diff = []
        for b in rows[1:]:
            if (a["case"], a["limit"]) != (b["case"], b["limit"]):
                raise ValueError("Unmatched requests")
            if a["tokens"] != b["tokens"]:
                idx = next((i for i, pair in enumerate(zip(a["tokens"], b["tokens"]))
                            if pair[0] != pair[1]), min(len(a["tokens"]), len(b["tokens"])))
                diff.append(str(idx + 1))
            elif a["stop_type"] != b["stop_type"]:
                diff.append("stop")
            else:
                diff.append("match")
        rates = [f'{r["timings"]["predicted_per_second"]:.2f}' if len(r["tokens"]) > 1
                 else "—" for r in rows]
        print("|", " | ".join([a["case"], str(a["limit"]), *rates, " / ".join(diff)]), "|")


if __name__ == "__main__":
    main()
