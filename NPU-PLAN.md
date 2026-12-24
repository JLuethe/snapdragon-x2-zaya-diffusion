# Primary objective — all ZAYA neural computation on Hexagon v81

[Numerical correctness plan and acceptance criteria](NPU-CORRECTNESS.md)

The rebuilt single-attempt plugins passed [five post-reboot probes](NPU-PROGRESS.md#post-reboot-validation). The original mapping failure remains unexplained. Throughput measurements predate the rebuild.

The target is correct autoregressive and TiDAR inference on the Snapdragon X2 Elite Extreme, with Oryon handling tokenization, API service and orchestration. The [checklist](NPU-PROGRESS.md) tracks evidence. Read the [architecture](NPU-ARCHITECTURE.md), [operation matrix](NPU-COMPATIBILITY.md), [measurements](NPU-BENCHMARKS.md) and [open issues](NPU-BLOCKERS.md) together.

## Acceptance gates

1. Record scheduler splits, logical copies and hardware events against the same prompt IDs. Preserve CPU, projection-only and failed controls. A placement line cannot pass this gate.
2. Compare every active final-block intermediate with a CPU capture. Separate the first rounding difference from the first large error. Keep original files and parameters unchanged.
3. Profile kernels, queue calls and waits. Optimize only measured bottlenecks. Keep changes opt-in until they reproduce on the raw suite.
4. Check a single operation, one block, 4, 10, 20 and 40 blocks, then embedding, vocabulary projection, greedy selection and both speculative paths. Require timed weight events per block, no unaccounted model execution and a negative fallback test.
5. Compare against the best measured CPU on the same inputs. Qualify all-layer correctness before claiming zero CPU model compute. Then target faster decode than the optimized CPU. Track 50, 75 and 100 tokens/s separately as goals.
6. Publish source, metadata, correctness failures and measurement methods. Exclude private logs, weights, SDK code, objects and credentials.

## Reproduce on the A16

Start with [the pinned build](REPRODUCE.md) and [v81 prerequisites](HEXAGON.md). These experiments require the Unix Makefiles build tree, matching unity sources and object files, sibling lab guard, working PRIME FastRPC library, local Qualcomm headers and a built v81 plugin. The capture comparator needs NumPy. Use a clean checkout of the pinned llama.cpp revision. The generated libraries are private and shadow the original libraries in one process.

```bash
guard_build() {
    python3 ../snapdragon-x2-hexengine-lab/scripts/guard.py --monitor-memory \
        --stop-c 75 --growth-gib 1 --seconds 7200 -- taskset -c 0-3 "$@"
}
guard_build scripts/npu/build.sh
guard_build python3 scripts/npu/layout.py
# Optional historical control with the original rollback slots
guard_build python3 scripts/npu/layout.py --legacy
```

Start one guarded local server at a time on 127.0.0.1 port 8080. Stop it before starting another. The strict launcher uses the FP16 policy with the standard expert solver. The alternate solver is available through the trial harness.

```bash
./run-zaya --npu-only
./run-zaya --npu-only draft-tidar
./run-zaya --npu-only draft-tidar-sf
```

The following are separate experiments. Each command runs the guard internally. Use a unique label for new trials. Check the previous result, temperatures and FastRPC cleanup before continuing. Never loop on errors. Do not repeat the thermal stop.

```bash
python3 scripts/npu/smoke.py none
scripts/npu/widths.sh shape
scripts/npu/scale.sh scale
scripts/npu/bench.sh ref reference
scripts/npu/bench.sh head hybrid
scripts/npu/bench.sh queue profile
scripts/npu/bench.sh device resident
scripts/npu/bench.sh sleep blocking
scripts/npu/bench.sh expert experts
scripts/npu/bench.sh raw raw
scripts/npu/bench.sh standard raw-standard
python3 scripts/npu/run.py raw-cpu --raw --checkpoints-off
```

For individual probes, use the same eight-token prefix. The deliberately rejected block trial must fail with a CPU GET_ROWS message. The legacy trials reproduce incorrect results.

```bash
probe() {
    python3 scripts/npu/run.py "$@" --trace --width 8 --cases sequence --tokens 2
}
probe orig8 --target block
probe layout8 --target block --layout
probe live-hvx --target block --layout --math hvx
probe fp16-trace --target block --layout --math fp16
probe cap8-cpu --layout --capture
probe cap8-block --target block --layout --capture
probe cap8-hvx --target block --layout --capture --math hvx
probe cap8-nofwht --target block --layout --capture --math nofwht
probe fp16-capture --target block --layout --capture --math fp16
guard_build python3 scripts/npu/diff.py local/npu/cap8-cpu local/npu/fp16-capture local/npu/delta-fp16.csv
python3 scripts/npu/run.py ar9 --layout --width 8 --tokens 9 --cases sequence
python3 scripts/npu/run.py expert-probe --target resident --layout --math fp16 --strict --sampling --experts --trace --cases sequence --width 8 --tokens 9 --mode draft-tidar-sf
python3 scripts/npu/run.py res-draft-tidar --target resident --layout --legacy --math fp16 --mode draft-tidar --trace --cases sequence --width 8 --tokens 9
python3 scripts/npu/run.py res-draft-tidar-sf --target resident --layout --legacy --math fp16 --mode draft-tidar-sf --trace --cases sequence --width 8 --tokens 9
python3 scripts/npu/run.py reject --target block --strict --layout --math fp16 --cases sequence --width 8 --tokens 2
```

Run `python3 scripts/npu/accuracy.py` and `python3 scripts/npu/evidence.py` from the repository root to regenerate the summaries from the named local trials. Review changes before publishing. Run `python3 -m unittest discover -s tests` for offline checks. Keep diagnostic binaries and private logs under ignored local/npu. Removing the isolated build from the library path restores the original runtime.

After the fresh raw CPU run, collect fixed-history comparisons. The second smoke test deliberately requests pre-sampling probabilities. It expects server termination with status 78 and must be run without other clients.

```bash
scripts/npu/replay.sh prefix
python3 scripts/npu/accuracy.py --margins prefix-cpu prefix-standard prefix-experts prefix-f32
python3 scripts/npu/smoke.py none --reject-sampling
```

## Offline convolution control

The [hardware stop](NPU-BLOCKERS.md#hardware-stop-on-23-december-2026) occurred before the experimental CCA graph ran. The later guarded device checks are described below. The synthetic control links the CPU backend directly, needs no weights and never opens a DSP session. Use the build guard defined above.

```bash
guard_build python3 scripts/npu/layout.py --cca
guard_build c++ -O2 -std=c++17 -Ilocal/llama/ggml/include scripts/npu/check-cca.cpp \
    -Lbuild/bin -lggml-cpu -lggml-base -Wl,-rpath,"$PWD/build/bin" -o local/npu/check-cca
guard_build local/npu/check-cca
```

## Post-boot access check

Before device initialization, the experimental launcher checks for read and write access to the non-secure CDSP and the render node. Temporary device permissions can disappear on reboot. A denied capability query can lead the backend to select v73 on this v81 machine. Stop there and check permissions. Do not override the architecture or open the secure device.

Once access and guard conditions are confirmed, `scripts/npu/map-check.sh` runs one guarded diagnostic with the single-attempt standard plugin. It sends two 1,024-element vectors directly to HTP0 and checks the sum, a positive-cycle DSP event and the FastRPC reference count after process exit. It loads no model. Inspect the private diagnostic log for the v81 session and buffer lifecycle before continuing. A small-buffer pass alone cannot establish that a full model mapping works.

## Incremental ranking experiments

Use the same guard and one trial at a time. The probability diagnostics use the host for sampling. The separate strict dispatch checks use device sampling. The optional variants use their own plugins. Keep the standard launcher unchanged.

```bash
python3 scripts/npu/run.py step-cpu --checkpoints-off --incremental
scripts/npu/steps.sh step
guard_build scripts/npu/plugins.sh
python3 scripts/npu/run.py vector-check --target resident --layout --strict --math fp16 --sampling --vector --trace --cases sequence --width 8 --tokens 9 --mode draft-tidar
scripts/npu/steps.sh vector --vector
python3 scripts/npu/step_report.py --vector
```

The reducer uses the local raw CPU, standard raw controls, ar9 and postboot-draft-tidar trials described above. Compare scores only where the saved shared_history flag is true. Keep requests with changed prefixes in the report to expose regressions.

For the paired raw sequence tests use the same build and the existing standard plugin. Inspect the result and FastRPC release after each launch. The vocabulary variant changes only eligibility for the tied output matrix. The three-token controls use the standard solver.

```bash
sequence_probe() {
    python3 scripts/npu/run.py "$1" --target resident --layout --strict --math fp16 --sampling \
        --trace --raw-sequence --tokens 15 --mode "$2" "${@:3}"
}
sequence_probe seq-standard draft-tidar
sequence_probe seq-vocab draft-tidar --vocab
sequence_probe three-draft-tidar draft-tidar --draft-max 3
sequence_probe three-draft-tidar-sf draft-tidar-sf --draft-max 3
python3 scripts/npu/step_report.py --vector --vocab
```

## Accepted-prefix routing comparison

Build a separate scheduler library after the standard build. Stop if either run changes the control completion or verification alignment. The reducer checks all 16 entries of each expert permutation, the skip flags, token history and both stop reasons.

```bash
guard_build scripts/npu/build.sh --routes-only
python3 scripts/npu/run.py routing-none --target resident --layout --math fp16 --strict --sampling --trace --raw-sequence --tokens 15 --mode none --routes
python3 scripts/npu/run.py routing-draft-tidar --target resident --layout --math fp16 --strict --sampling --trace --raw-sequence --tokens 15 --mode draft-tidar --routes
python3 scripts/npu/routes.py
```

## Short persistent-state and mapping checks

Build the current plugins and the routes-only scheduler. The state capture mode samples a single sequence with a specific graph schedule and validates the resulting positions. The mapping trial uses two uncached requests. Each of these trials has a two-minute guard timeout. Stop after any error.

```bash
state_probe() {
    python3 scripts/npu/run.py "$1" --target resident --layout --math fp16 --strict --sampling \
        --trace --raw-sequence --tokens 15 --mode "$2" --state "${@:3}"
}
state_probe persistent-none none
state_probe persistent-draft-tidar draft-tidar
state_probe qkv-draft-tidar draft-tidar --qkv
python3 scripts/npu/states.py
python3 scripts/npu/run.py map-standard --maps --trace --target resident --layout --math fp16 --strict --sampling --cases sequence --width 8 --tokens 9 --repeat 2
python3 scripts/npu/mapping.py
```

## Short device checks

Use the existing pinned build, guarded build helper and single-attempt standard plugin. Run each command separately and inspect the result and module references before the next trial. Stop on any failure. The diagnostic model runs below have a 120-second guard and the standalone probe has a 90-second guard. Use fresh result labels for new experiments.

```bash
guard_build python3 scripts/npu/layout.py --top1
guard_build python3 scripts/npu/layout.py --cca-shaped
base=(--target resident --strict --layout --math fp16 --sampling)
probe=(--trace --raw-sequence --tokens 15)
python3 scripts/npu/run.py top1-check "${base[@]}" "${probe[@]}" --mode draft-tidar --top1
python3 scripts/npu/run.py top1-suite "${base[@]}" --raw --mode draft-tidar --top1
python3 scripts/npu/run.py cca-shaped-check "${base[@]}" "${probe[@]}" --mode none --cca-shaped
python3 scripts/npu/run.py cca-shaped-suite "${base[@]}" --raw --mode none --cca-shaped
scripts/npu/verify.sh
```

The standalone check extracts the chain builder from the local checkout into a private build directory. The offline test command is `python3 -m unittest discover -s tests`. To regenerate [aggregate results](results/npu/short-checks.json) from the original named trials, use `python3 -m scripts.npu.short_report local/npu/verify.XXXXXX/run.log` with the directory printed by the launcher. The reducer also requires the archived flat CCA probe, CPU suite and standard mode controls.
