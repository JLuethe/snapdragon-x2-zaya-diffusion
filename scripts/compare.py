"""Compare a single local GGUF across three llama-server decoding modes."""
import argparse
import json
from pathlib import Path
import socket
import subprocess
import time
import urllib.error
import urllib.request

MODES = ("none", "draft-tidar", "draft-tidar-sf")
CASES = {
    "sequence": "Continue the numbers in ascending order.\n1, 2, 3, 4, 5, 6, 7,",
    "python": "def merge_sorted(left: list[int], right: list[int]) -> list[int]:\n    \"\"\"Merge two sorted lists without sorting the result.\"\"\"\n",
    "json": 'Complete this JSON array of planets and their order from the Sun.\n[{"planet":"Mercury","order":1},',
    "prose": "Explain why the sky looks blue in three sentences.\nThe sky looks blue because",
    "repeat": "red green blue " * 10,
    "long": "The lighthouse stands on an island. " * 256 + "\nWhere is the lighthouse?\n",
}


def chat_prompts():
    from jinja2.sandbox import ImmutableSandboxedEnvironment
    from tokenizers import Tokenizer

    root = Path("models/source")
    template = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True).from_string(
        (root / "chat_template.jinja").read_text())
    tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
    prompts = {}
    for name, text in CASES.items():
        rendered = template.render(messages=[dict(role="user", content=text)], tools=None,
                                   bos_token="<bos>", enable_thinking=False,
                                   add_generation_prompt=True)
        prompts[name] = tokenizer.encode(rendered, add_special_tokens=False).ids
        if prompts[name][0] != 2 or prompts[name][1] == 2:
            raise ValueError("Expected a single BOS")
    return prompts


def requests(full):
    cases = [("sequence", 32), ("python", 32), ("json", 32)]
    if full:
        cases += [("sequence", n) for n in (1, 7, 8, 15, 16, 17, 128)]
        cases += [(k, 48) for k in ("prose", "repeat", "long", "python")]
    return cases


def trial(args, mode):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    switches = [] if mode == "none" else ["--spec-draft-n-max", "7"]
    if args.no_repack:
        switches.append("--no-repack")
    cmd = [args.server, "-m", args.model, "--host", "127.0.0.1", "--port", str(port),
           "-ngl", "0", "-t", str(args.threads), "-tb", str(args.threads), "-c", "4096",
           "-np", "1", "--spec-type", mode, *switches]
    rows = []
    with (args.out / f"{mode}.log").open("x") as log:
        print(cmd, file=log, flush=True)
        proc = subprocess.Popen(cmd, stdout=log, stderr=log)
        try:
            for _ in range(600):
                if proc.poll() is not None:
                    raise RuntimeError(f"server exited {proc.returncode}")
                try:
                    with urllib.request.urlopen(base + "/health", timeout=1) as response:
                        if response.status == 200:
                            break
                except (urllib.error.URLError, TimeoutError):
                    time.sleep(.2)
            else:
                raise TimeoutError("server startup")
            for key, limit in args.suite:
                body = dict(prompt=args.prompts[key], n_predict=limit, temperature=0, seed=17,
                            repeat_penalty=1.0, cache_prompt=False, return_tokens=True)
                req = urllib.request.Request(base + "/completion", json.dumps(body).encode(),
                                             {"Content-Type": "application/json"})
                start = time.monotonic()
                with urllib.request.urlopen(req, timeout=args.timeout) as response:
                    data = json.load(response)
                elapsed = time.monotonic() - start
                row = {field: data[field] for field in
                       ("tokens", "stop_type", "timings", "tokens_predicted", "truncated")}
                row.update(case=key, limit=limit, elapsed_ms=round(elapsed*1000, 2))
                rows.append(row)
                with (args.out / f"{mode}.jsonl").open("a") as f:
                    print(json.dumps(row), file=f)
                t = row["timings"]
                print(mode, key, limit, len(row["tokens"]), row["stop_type"],
                      "drafts", t.get("draft_n", 0), "accepted", t.get("draft_n_accepted", 0),
                      "tok/s", round(t["predicted_per_second"], 2), flush=True)
                if row["truncated"] or not row["tokens"] or len(row["tokens"]) > limit:
                    raise ValueError("invalid completion")
        finally:
            proc.terminate()
            try:
                proc.wait(10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("out", type=Path)
    parser.add_argument("--server", default="build/bin/llama-server")
    parser.add_argument("--threads", type=int, default=4)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--full", action="store_true")
    selection.add_argument("--long-only", action="store_true",
                           help="Run only the long-context request from the full suite")
    parser.add_argument("--start-at", type=int, default=1,
                        help="First request to run (one-based), writing to a new directory")
    parser.add_argument("--timeout", type=float, default=900, help="Socket timeout per request in seconds")
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    parser.add_argument("--chat", action="store_true", help="Use the pinned template and tokenizer")
    parser.add_argument("--no-repack", action="store_true")
    args = parser.parse_args()
    args.suite = requests(args.full or args.long_only)
    if args.long_only:
        args.suite = [(key, limit) for key, limit in args.suite if key == "long"]
    if not 1 <= args.start_at <= len(args.suite):
        parser.error("--start-at must identify a request in the selected suite")
    args.suite = args.suite[args.start_at - 1:]
    args.prompts = chat_prompts() if args.chat else CASES
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "inputs.json").write_text(json.dumps(args.prompts, indent=2))
    results = {}
    failures = []
    for mode in args.modes:
        try:
            rows = trial(args, mode)
            results[mode] = rows
            drafts = sum(r["timings"].get("draft_n", 0) for r in rows)
            if (mode == "none") != (drafts == 0):
                failures.append(f"{mode} unexpected draft count {drafts}")
        except (RuntimeError, ValueError, OSError, KeyError) as error:
            failures.append(f"{mode} {error}")
    if "none" in results:
        for mode, rows in results.items():
            for a, b in zip(results["none"], rows, strict=True):
                if a["tokens"] != b["tokens"] or a["stop_type"] != b["stop_type"]:
                    i = next((i for i, pair in enumerate(zip(a["tokens"], b["tokens"]))
                              if pair[0] != pair[1]), min(len(a["tokens"]), len(b["tokens"])))
                    failures.append(f"{mode} {a['case']} {a['limit']} mismatch at token {i + 1}")
    if failures:
        raise SystemExit("\n".join(failures))


if __name__ == "__main__":
    main()
