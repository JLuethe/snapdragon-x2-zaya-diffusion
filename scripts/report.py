"""Summarize matched runs from compare.py and flag the first different token."""
import argparse
import json
from pathlib import Path

from compare import CASES, MODES, requests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--check-full", action="store_true",
                        help="Require the complete 14-request suite and active speculation")
    args = parser.parse_args()
    runs = []
    for mode in MODES:
        lines = (args.directory / f"{mode}.jsonl").read_text().splitlines()
        if not lines:
            raise ValueError(f"Empty run for {mode}")
        runs.append([json.loads(line) for line in lines])
    failures = []
    if args.check_full:
        inputs = args.directory / "inputs.json"
        if inputs.exists() and json.loads(inputs.read_text()) != CASES:
            raise ValueError("Unexpected raw prompts")
        for mode, run in zip(MODES, runs):
            if [(r["case"], r["limit"]) for r in run] != requests(True):
                raise ValueError(f"{mode} does not contain the full suite in order")
            for row in run:
                if (not row["tokens"] or row["truncated"] or
                        row["stop_type"] not in ("limit", "eos") or
                        (row["stop_type"] == "limit" and len(row["tokens"]) != row["limit"]) or
                        len(row["tokens"]) != row["tokens_predicted"] or
                        len(row["tokens"]) > row["limit"]):
                    raise ValueError(f"{mode} invalid completion")
                drafts = row["timings"].get("draft_n", 0)
                if mode == "none" and drafts:
                    raise ValueError("Baseline used speculation")
                if mode != "none" and len(row["tokens"]) >= 7 and not drafts:
                    raise ValueError(f"{mode} missing drafts for {row['case']}")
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
        if diff != ["match", "match"]:
            failures.append(f"{a['case']}/{a['limit']}")
        rates = [f'{r["timings"]["predicted_per_second"]:.2f}' if len(r["tokens"]) > 1
                 else "—" for r in rows]
        print("|", " | ".join([a["case"], str(a["limit"]), *rates, " / ".join(diff)]), "|")
    if failures and args.check_full:
        raise SystemExit("Diverged on " + ", ".join(failures))


if __name__ == "__main__":
    main()
