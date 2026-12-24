# ZAYA layer zero after embedding lookup

**The largest reduction in projection error came from reproducing the CPU activation quantization on Hexagon.** The isolated path covers input scaling, weighted RMS normalization and the raw Q, K and V projections. It stops before convolution, positional encoding, attention, cache updates and sampling. The full-model regression score remains 23/42. No default, GGUF or installed DSP library changed.

[Aggregate measurements and timed operation counts](results/npu/layer0.json) · [Replay harness](scripts/npu/layer0.cpp) · [Custom HVX reduction](scripts/npu/pairwise.inc)

## Scaling and normalization

The input is the captured CPU embedding for ID 231757, the first generated token after the 1,801-token prompt. Repeating it at widths 1, 8 and 16 controls for content. The graph adds the input bias, multiplies by the input scale, normalizes over 2,048 coordinates with epsilon 0.00001 and multiplies by the layer-zero attention gain.

Each entry is the relative L2 distance from the FP32 CPU stage. All three widths gave the same results. The half path rounds its input before addition, so these are cumulative differences.

| Output | HTP0 FP32 | HTP0 FP16 |
|---|---:|---:|
| Bias addition | 0 | 0.0002273 |
| Input scaling | 0 | 0.0003036 |
| RMS normalization | 0 | 0.0003808 |
| Weighted normalization | 0 | 0.0004370 |

CPU fusion initially left the intermediate RMS buffer unwritten. That trial was discarded. Marking each stage as an output made the intermediate observable. Independent scalar calculations matched CPU addition and scaling exactly. Maximum absolute differences for RMS and weighted normalization were 3.06e-7 and 5.06e-7 or less. Isolated CPU Q and K were within 3.82e-6 of the saved CPU state, and the delayed half of V matched exactly.

## Projection arithmetic

All isolated projections receive the same CPU-normalized FP32 input. The reference is the pinned CPU backend on the original GGUF. Relative L2 means the Euclidean norm of the difference divided by the norm of the reference. Width 1 dispatched to HVX even under the HMX preference. The profile confirmed HMX at widths 8 and 16 and HVX at all three widths under the vector policy.

| Path | Width | Q relative L2 | K relative L2 | V relative L2 |
|---|---:|---:|---:|---:|
| Tiled HVX | 1 | 0.004506 | 0.001443 | 0.011645 |
| Tiled HMX | 8 | 0.004395 | 0.001602 | 0.010717 |
| Flat weights and FP32 products | 1 | 0.004393 | 0.001588 | 0.010704 |
| Flat weights and CPU-style activation rounding | 1 | 1.21e-7 | 8.23e-8 | 2.12e-7 |

The raw FP32 product path was within 1.83e-7 relative L2 of high-precision dot products on decoded GGUF rows. CPU agreement remained worse because the pinned ARM Q4_K and Q6_K dot products use Q8_K activations. The tiled HVX path selects Q8_1 for Q4_K and Q8_0 for Q6_K. The CPU and HTP0 references are different arithmetic targets.

The [device graph](scripts/npu/layer0.cpp) finds the maximum magnitude per group of 256 activations, maps values to a symmetric 127-step grid, rounds using FP32 integer spacing and reconstructs the products in FP32. The 2,048 recovered activation codes matched the CPU-style calculation on the diagnostic row. Reconstructed values differed by at most 4.77e-7. The graph uses a bounded denominator for zero blocks. Division order and values near a rounding boundary can still change codes on other inputs.

## HMX and HVX accumulation test

The two solvers received the same F16 weight matrix and eight identical F32 activation rows of ones. Each sum includes +1 and −1 at varying positions with small, exactly representable increments. The first group sums to a representable half value. The second sums to a midpoint between adjacent half values.

| Timed kernel | Exact on representable sums | Exact on midpoints | Matches rounded half on midpoints |
|---|---:|---:|---:|
| HMX tiled | 1,024/1,024 | 0/1,024 | 1,024/1,024 |
| HVX tiled | 1,024/1,024 | 1,024/1,024 | 0/1,024 |

HMX returned F32 values consistent with FP16 rounding, with maximum absolute error 0.00048828125. This test cannot distinguish internal accumulator width from rounding during export. It isolates effective output precision on this F16 workload. Quantized projections also differ in weight packing and activation handling.

## Kernel experiment and held-out check

The integrated diagnostic uses a single direct HTP0 graph per embedding, reusing the activation grid across Q, K and V. It reads results only after the graph completes. The CPU control runs in a separate process. The first set includes all 16 distinct IDs in the saved prompt and first generated input. The held-out set covers 64 disjoint vocabulary rows selected deterministically before running the comparison. Each experiment processes one embedding at a time. Generated answers remain untested with this prototype.

The custom v81 specialization reduces 64 vectors of 32 products using a balanced tree. Two separately linked private DSP builds tested qf32 and native single-precision additions. The table gives the **worst per-input relative L2** against CPU for each projection. Both the stock and custom reductions here use the corrected activation graph.

| Reduction | Inputs | Q | K | V |
|---|---:|---:|---:|---:|
| Stock | 16 | 2.12e-7 | 1.85e-7 | 2.65e-7 |
| Balanced qf32 | 16 | 3.00e-7 | 2.03e-7 | 6.48e-7 |
| Balanced FP32 | 16 | 1.94e-7 | 1.76e-7 | 2.29e-7 |
| Stock | 64 held out | 2.44e-7 | 2.33e-7 | 3.10e-7 |
| Balanced FP32 | 64 held out | 2.35e-7 | 2.28e-7 | 2.63e-7 |

The FP32 variant reduced worst relative error modestly. The qf32 variant regressed and was excluded from the held-out comparison. Profiles establish HTP0 SUM_ROWS execution. Kernel attribution uses the private DSP search path and changed numerical output. The profiler labels both builds SUM_ROWS.

The diagnostic materializes full decoded matrices and products. That costs about 24 MiB for layer-zero Q/K/V intermediates alone. It is a correctness prototype. The next step is a tiled implementation that reuses scratch space, then a guarded layer substitution to measure the disputed logit margins. The earlier [full-model teardown failure](NPU-BLOCKERS.md#flat-input-experiment-stopped-during-teardown) remains open. This work did not retry it.

## Reproduction

Use the pinned [local build and safety procedure](NPU-PLAN.md#short-device-checks), the original Q4_K_M file and the private [CPU boundary capture](NPU-CORRECTNESS-RESULTS.md#reproduction). Python 3.12 or later is required for the offline reducer. Run each command individually and record its printed directory under the indicated label. Check the guard and FastRPC status after each device run. Stop on failure. The harness uses a 90-second cap, AC and memory checks, 75 °C limit, and a fresh private directory.

```bash
scripts/npu/layer0.sh cpu
# Set cpu to the printed CPU directory before the device checks.
scripts/npu/layer0.sh hmx "$cpu"
scripts/npu/layer0.sh hvx "$cpu"
scripts/npu/layer0.sh precise "$cpu"
scripts/npu/layer0.sh match "$cpu"
scripts/npu/layer0.sh sum-hmx "$cpu"
scripts/npu/layer0.sh sum-hvx "$cpu"
scripts/npu/layer0.sh pipeline "$cpu"
scripts/npu/layer0.sh held "$cpu"
```

The private kernel build reuses the existing v81 CMake objects and recompiles only the reduction unit. Save the two printed build directories as qf_build and sf_build. Each run uses its own DSP path. The installed libraries stay unchanged.

```bash
guard=(python3 ../snapdragon-x2-hexengine-lab/scripts/guard.py --monitor-memory --stop-c 75 --growth-gib 1 --seconds 90 -- taskset -c 0-3)
"${guard[@]}" python3 scripts/npu/pairwise.py
"${guard[@]}" python3 scripts/npu/pairwise.py --sf
scripts/npu/layer0.sh pipeline "$cpu" "$qf_build"  # pairwise
scripts/npu/layer0.sh pipeline "$cpu" "$sf_build"  # sf
scripts/npu/layer0.sh held "$cpu" "$sf_build"      # held_sf
"${guard[@]}" python3 -m scripts.npu.layer0_report --cpu "$cpu" --hmx "$hmx" --hvx "$hvx" \
    --precise "$precise" --match "$match" --pipeline "$pipeline" --pairwise "$pairwise" \
    --sf "$sf" --sum-hmx "$sum_hmx" --sum-hvx "$sum_hvx" --held "$held" --held-sf "$held_sf"
python3 -m unittest discover -s tests
```

Only aggregate errors and profile counts belong in the public report. Keep binaries, generated source, weights, raw arrays and logs private.
