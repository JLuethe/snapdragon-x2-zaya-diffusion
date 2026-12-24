# Reproduce the CPU experiment

Use Linux ARM64 with Git, CMake, a C++17 compiler, Python 3.12 and a recent huggingface_hub. Allow 55 GiB of scratch above the machine's storage reserve. Run the commands from the project root, one heavy job at a time. On the A16 use a power and temperature monitor, as described in [the lab plan](PLAN.md). These commands do not enforce the thermal limit themselves.

## Build the pinned runtime

The TiDAR code under test is an experimental llama.cpp pull request. The commands below isolate the checkout from any system runtime.

```sh
mkdir -p local models
git init local/llama
git -C local/llama fetch --depth=1 https://github.com/ggml-org/llama.cpp.git 2aefca1ff323eda6bf667344c5b63e90704ae706
git -C local/llama checkout --detach FETCH_HEAD
cmake -S local/llama -B build -DCMAKE_BUILD_TYPE=Release \
  -DGGML_NATIVE=ON -DGGML_OPENMP=ON -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_UI=OFF
cmake --build build --target llama-quantize llama-server -j 2
build/bin/llama-server --help | grep tidar
```

## Download one published GGUF

Use the Hugging Face CLI and choose one filename. The conversion step below is optional when using these files. The project checksums include the `models/` prefix.

```sh
repo=Jpluethe/ZAYA1.5-8B-Diffusion-Snapdragon-X2-GGUF
model=ZAYA1.5-8B-Diffusion-TiDAR-Q4_K_M.gguf
# For the reference run, use this instead
# model=ZAYA1.5-8B-Diffusion-TiDAR-BF16.gguf
hf download "$repo" "$model" --local-dir models
grep -F "  models/$model" results/SHA256SUMS | sha256sum -c -
python3 scripts/check_heads.py "models/$model"
build/bin/llama-server -m "models/$model" -ngl 0 -t 4 -tb 4 -np 1 -c 4096 --host 127.0.0.1 --spec-type none
```

Use `--no-repack` for the BF16 reference. For experimentation, replace `--spec-type none` with `--spec-type draft-tidar --spec-draft-n-max 7` or `--spec-type draft-tidar-sf --spec-draft-n-max 7`. The local server binds to loopback. Stop with Ctrl+C before switching modes.

## Build the GGUF

Use a converter environment with the pinned checkout's conversion dependencies. The lab environment uses CPU PyTorch 2.11.0, Transformers 4.57.6, NumPy 2.2.6 and sentencepiece 0.2.3. The downloader needs Python 3.11+ and huggingface_hub. Use a separate environment for the downloader if needed.

```sh
python3 scripts/fetch.py
PYTHON=python3 scripts/convert.sh
```

The downloader checks all 42 safetensors files against the pinned revision's SHA-256 metadata. Conversion writes a BF16 intermediate and requests Q4_K_M with a Q8_0 draft projection and F16 Markov matrices. The script reuses existing final filenames. Use a clean models directory when changing settings. Confirm the actual head types in the printed header and quantizer log.

## Compare greedy completions

```sh
python3 -m unittest discover -s tests
python3 scripts/compare.py models/ZAYA1.5-8B-Diffusion-TiDAR-Q4_K_M.gguf local/smoke
```

Choose a fresh output directory for each run. The driver starts one loopback server at a time. It uses raw completion prompts, temperature zero, four threads, one slot, a 4096-token context and no GPU layers. Each mode receives the same three prompts. Inspect the JSONL files for tokens, elapsed time, server timings and draft counts. The process fails on missing speculation, server errors, or a token or stop-reason mismatch against the ordinary run. Use `--full` for output boundaries, repetition and a longer context. The short checks diagnose correctness and cannot establish a general speedup.

## A16 validation runs

The first six-job compilation reached the 75°C guard limit and was stopped. The build finished with two jobs on cores 0–4. The successful conversion ran on cores 0–3 with two quantizer threads. For A16 hardware runs, apply the guard from the sibling [HexEngine lab](https://github.com/JLuethe/snapdragon-x2-hexengine-lab). With the converter environment active, run the following from the project root. The raw and no-repack comparisons currently exit 1 on the documented output differences. Run each independently.

```sh
guard_a16() {
  python3 ../snapdragon-x2-hexengine-lab/scripts/guard.py --monitor-memory \
    --stop-c 75 --growth-gib 1 --seconds 7200 -- taskset -c 0-3 "$@"
}
guard_a16 python3 scripts/verify_bf16.py
model=models/ZAYA1.5-8B-Diffusion-TiDAR-Q4_K_M.gguf
guard_a16 python3 scripts/compare.py "$model" local/chat-test --chat
guard_a16 python3 scripts/compare.py "$model" local/raw-test --full
guard_a16 python3 scripts/compare.py "$model" local/control-test --no-repack
python3 scripts/report.py local/chat-test
```

Chat mode requires Jinja2 and tokenizers. The BF16 comparison uses NumPy and the pinned checkout's gguf-py. Verify file identity with `sha256sum -c results/SHA256SUMS` when using the exact local artifacts.

## BF16 chat check

The test harness renders chat inputs using the pinned source tokenizer and template. Download `tokenizer.json` and `chat_template.jinja` if you skipped the full source download. Use the guard function above on the A16.

```sh
hf download Zyphra/ZAYA1.5-8B-Diffusion tokenizer.json chat_template.jinja --revision 78515d407392a24f39c3791254ec3e149de85153 --local-dir models/source
guard_a16 python3 scripts/compare.py models/ZAYA1.5-8B-Diffusion-TiDAR-BF16.gguf local/bf16-chat --chat --no-repack
python3 scripts/report.py local/bf16-chat
```

## Check raw BF16 completions

Use the same guard and thread placement as above. Leave repacking disabled to limit memory use. The long prompt alone took about four minutes in the ordinary run. The driver allows 900 seconds per request.

```sh
bf16=models/ZAYA1.5-8B-Diffusion-TiDAR-BF16.gguf
guard_a16 python3 scripts/compare.py "$bf16" local/bf16-full --full --no-repack
python3 scripts/report.py local/bf16-full --check-full
```

To repeat just the long prompt after building the optional backend below, run the following. This three-mode check has its own ordinary baseline. For an interrupted suite, `--full --start-at 13` runs requests 13 and 14 in a fresh directory. Only combine runs after checking their model, settings, prompts and request order.

```sh
guard_a16 python3 scripts/compare.py "$bf16" local/bf16-long --long-only --server scripts/consistent-server
python3 scripts/report.py local/bf16-long
```

## Compare Q4_K_M with consistent CPU kernels

Build the pinned server first. The following requires GNU patch and the pinned git checkout at `local/llama`. The build script extracts a fresh copy under `local/` and builds a separate CPU library. The wrapper loads that library for one server process and disables weight repacking. Repeat the build after changing the runtime.

```sh
model=models/ZAYA1.5-8B-Diffusion-TiDAR-Q4_K_M.gguf
guard_a16 scripts/build-consistent.sh
guard_a16 python3 scripts/compare.py "$model" local/consistent-raw --server scripts/consistent-server --full
python3 scripts/report.py local/consistent-raw --check-full
guard_a16 python3 scripts/compare.py "$model" local/consistent-chat --server scripts/consistent-server --chat
python3 scripts/report.py local/consistent-chat
```

On the prepared A16, use `./run-zaya --consistent` for the matching ordinary baseline and `./run-zaya --consistent draft-tidar-sf` or `./run-zaya --consistent draft-tidar` for speculation. Omit `--consistent` to restore the stock path. Compare results within each configuration.

### Replay a fixed prefix

This probe restores the prompt state before each trial and feeds the original ordinary token IDs in groups of 1, 2, 4, 8 or 16. It scores each position up to the first original difference without drafting or rolling back rejected tokens. The CSV reports the largest absolute change across the vocabulary against width 1 for the same backend and prefix. Positions start at 1. The ordinary and TiDAR ID columns track the original disagreement at the target position. Server prompt batching can differ from this standalone probe.

```sh
python3 scripts/replay_cases.py > local/replay-input
guard_a16 c++ -std=c++17 -O1 scripts/replay.cpp -Ilocal/llama/include -Ilocal/llama/ggml/include \
    -Lbuild/bin -Wl,-rpath,"$PWD/build/bin" -lllama -lggml -lggml-base -o local/replay
guard_a16 local/replay "$model" local/replay-input repack > local/stock.csv
guard_a16 env LD_LIBRARY_PATH="$PWD/local/consistent:$PWD/build/bin" \
    local/replay "$model" local/replay-input plain > local/consistent.csv
```
