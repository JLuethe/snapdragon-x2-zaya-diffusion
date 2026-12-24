# Engineering checklist

## [Fused QKV precision experiment](NPU-FUSED.md)

- [x] Replace full decoded matrices and products with 720 KiB of tiled VTCM scratch.
- [x] Verify nine isolated layer-zero projections and inspect all 120 weight layouts.
- [x] Build opt-in staged dispatch and compare the scorer against archived failures.
- [x] Recover a clean full-model control and measure live layer zero. Q/K retained 11/14 autoregressive matches. Q/K/V dropped to 6/14.
- [x] Profile two-forward TiDAR through 1, 4, 10, 20 and 40 layers. Verify 12/14 exact requests with both four and forty layers.
- [ ] Resolve JSON and long-prompt differences and the ordinary sequence regression before promoting a candidate.
- [x] Profile single-forward TiDAR independently through 40 layers. Verify 4,800 custom events and 12/14 matches at 40 layers.

## Baseline and attribution

- [x] Preserve CPU and projection-only commands and their prior results. Validate the original hybrid consistency suite.
- [x] Review HexEngine lab guard and capture hooks, OpenCL attention replay, Dory and Nemotron Decision queue and PRIME work, gguf-precision-lab layout checks and earlier llama.cpp placement patches.
- [x] Capture observed operations, active placement, metadata, transfers, waits and timed HMX/HVX kernel families. Publish the [matrix](NPU-COMPATIBILITY.md).
- [x] Run pinned CPU references and isolate the last block with synchronized tensor captures.
- [ ] Audit arithmetic outside ggml, actual physical memory traffic, cache coherency operations and FastRPC transport time independently.

## Correctness and coverage

- [x] Verify the individual TiDAR projection. Fix strided CCA bias placement. Identify W8A8 numerical sensitivity and switch the experimental runtime to FP16 HMX with HVX available.
- [x] Compare every active final-block output on the eight-token prefill and one incremental step. Check stride, alignment, valid KV rows, finite values and relative errors.
- [x] Confirm selected weight families with timed events at 1, 4, 10, 20 and 40 blocks. Check widths 1, 7, 8, 16 and 24 in one block.
- [x] Move tied embedding, vocabulary projection, both Markov tables, rollback slot generation and greedy selection onto HTP0 in the profiled paths.
- [x] Test strict refusal with CPU embedding. Test the public launcher on nine tokens in each mode. Match the three fixed chat cases.
- [x] Compare the 14 raw requests in three modes with both solver policies and a fresh CPU control. Publish every first difference.
- [ ] Resolve raw completion differences with forced-prefix logits and top-two margins. Verify full-length rollback, multi-microbatch prompts, long generation and EOS boundaries.
- [ ] Establish all-layer numerical correctness across the suite and independent zero CPU model-compute evidence. These gates remain open.

## Optimization and benchmarking

- [x] Measure performance-core and lower-frequency CPU, one-block hybrid, projection-only hybrid, strict ordinary and both TiDAR modes. Record full CPU thermal stop.
- [x] Compare polling and blocking queue reads. Profile Q4_K and Q6_K grouped expert work. Implement opt-in small-batch HVX selection with VTCM checks.
- [x] Inventory existing fused projections and norms, persistent recurrent and KV buffers, device hidden state and cached draft graphs.
- [ ] Measure shape-specific crossovers for HMX batched matmul and HVX, including Q8_0 and FP16. Quantify repacking and padding costs before implementing new DSP kernels.
- [ ] Prototype fused router, skip and top-1, fused RMS and activation, grouped expert scheduling and CCA state updates where traces justify them.
- [ ] Reduce graph rebuilds, allocations, queue batches, host wakeups and hidden-state copies. Verify zero-copy mappings, persistent scratch and graph reuse with counters.
- [ ] Evaluate fused draft projection and Markov selection, device-side speculative prefix comparison and rollback. Check 1/7/8/16/24 tokens plus actual variable canvas widths.
- [ ] Obtain reliable power telemetry and total peak RAM. Repeat matched trials across cold and warm starts. Exceed the optimized CPU under the same accuracy and safety conditions. Stretch goals are 50, 75 and 100 decode tokens/s.

## Publication

- [x] Publish reproducible scripts, guard instructions, aggregate measurements, regression tests and limitations. Keep SDK files, model binaries, credentials and private logs out of version control.
- [ ] Promote a configuration only after its accuracy, host audit and repeated timing gates pass.

## Most recent checkpoint

- [x] Obtain top-five scores on the same forced prefixes. Reproduce the sequence ranking reversal between incremental decode and batched evaluation.
- [x] Confirm that requesting pre-sampling probabilities triggers the strict sampler refusal and exit 78.
- [x] Identify the two-tap CCA projection as a hot single-token path. Prototype a batched view of both taps. Verify the indexing independently on CPU.
- [x] Investigate the [FastRPC mapping stop](NPU-BLOCKERS.md#hardware-stop-on-23-december-2026) and compile single-attempt host plugins. No further DSP run before reboot.
- [ ] Resolve mapping lifetime and memory pressure. Measure CCA on device only after safety checks. Capture matched incremental states for the raw boundaries before promoting any experimental dispatch.

## Pre-reboot handoff · 23 December 2026

The server was stopped and the FastRPC module reference count was zero. All 16 offline tests passed. The [benchmark tables](NPU-BENCHMARKS.md) describe the earlier host plugins. The single-attempt replacements compiled, and the paired convolution passed 5,120 synthetic CPU checks. Neither result establishes device readiness.

### Resume after reboot

1. Confirm AC power, available memory, memory pressure, thermal headroom, the storage reserve and idle FastRPC references. Keep the lab guard active for every hardware test.
2. Review the [mapping failure](NPU-BLOCKERS.md#hardware-stop-on-23-december-2026). Start with one isolated small-buffer mapping and teardown diagnostic. Check the return status and reference count before loading weights. Stop on any failure. A reboot alone does not establish that the issue is fixed.
3. Validate the standard single-attempt plugin before trying either optimization. Compare the nine-token ordinary probe to the [saved IDs and device counters](results/npu/profiles.json), then check both TiDAR paths separately.
4. Investigate the [raw differences](results/npu/raw.csv) using incremental captures at sequence token 11 and long-prompt token 2. Keep the expert policy and paired convolution experimental until they pass independent correctness checks.

## Post-reboot validation

After the reboot, the non-secure CDSP node was root-only. The capability query failed and the backend selected v73. Restoring temporary read/write access for the local account allowed detection of v81. The new device preflight now checks access before initialization.

A direct 1,024-element ADD matched every expected result. The v81 log showed 36,589 cycles, a 12,288-byte tensor buffer and a 2 MiB backing mapping that was unmapped at teardown. The [five subsequent model probes](results/npu/postboot.json) each matched the same nine CPU tokens from an eight-token prompt. Each recorded all 40 layer weight sets, nine backend samples and zero active CPU graph nodes. FastRPC references returned to zero after each process. The highest sensor sample was 52.9 °C.

The standard plugin passed ordinary, two-forward and single-forward modes. The queue and expert variants passed single-forward. Queue profiling counted 22 successful write/read pairs. The expert variant recorded 480 HVX expert calls. These instrumented probes do not establish a throughput improvement, unrestricted zero fallback or a permanent fix for the earlier mapping failure. The paired convolution variant was excluded. Raw agreement remains open.

To reproduce, first run the [access and small-buffer checks](NPU-PLAN.md#post-boot-access-check). For each trial below, run one command at a time and inspect the guard, output and reference count before continuing. Use fresh trial directories. The reducer reads the original trial names.

```bash
postboot_probe() {
    python3 scripts/npu/run.py "$1" --target resident --layout --math fp16 --strict --sampling \
        --trace --cases sequence --width 8 --tokens 9 "${@:2}"
}
postboot_probe postboot-none --mode none
postboot_probe postboot-draft-tidar --mode draft-tidar
postboot_probe postboot-draft-tidar-sf --mode draft-tidar-sf
postboot_probe postboot-queue-draft-tidar-sf --mode draft-tidar-sf --queue
postboot_probe postboot-experts-draft-tidar-sf --mode draft-tidar-sf --experts
python3 scripts/npu/recovery.py
```

## Incremental disagreement checkpoint

- [x] Record actual top-five scores at five raw boundaries. All 20 CPU and standard device diagnostics reproduced their control IDs and stop reasons. See [incremental rankings](NPU-COMPATIBILITY.md#incremental-and-speculative-scores).
- [x] Test broad HVX preference, an isolated output-kernel change and a three-token draft limit. None resolved the sequence split at position 11. Keep the standard launcher and seven-token default.
- [x] Compare the [discrete routing decisions](results/npu/routes.csv) on the row predicting sequence token 11. All 40 selected experts and skip decisions agreed.
- [ ] Isolate differences in continuous scores, hidden values and prior state without changing fusion or output precision. The raw correctness gate remains open.

## Short validation pass

- [x] Check the [KV and recurrent state](NPU-COMPATIBILITY.md#persistent-attention-and-convolution-state) at positions 29, 35 and 39. Prefill endpoints match. Later differences start at layer zero. Preferring HVX for short Q/K/V projections alone did not correct token 11.
- [x] Trace [logical FastRPC mappings](results/npu/mapping.json) during two uncached requests. The previously failing 1,042,284,544-byte mapping succeeded. All ten unpinned mappings showed corresponding unmap events. One pinned 8,347,648-byte allocation had no explicit unmap event. Module references returned to zero. The peak sum of logged live mappings was 7,170,121,728 bytes. This does not measure physical RAM or establish cleanup after abnormal exit.
- [x] Replace the 16-way expert sort with direct ARGMAX in an isolated build. All 14 requests matched standard two-forward TiDAR. Six matched CPU. The separate skip decision remains in place.
- [x] Test both paired convolution graphs. The rank-preserving variant matched standard autoregressive output on 14/14 requests and CPU on 11/14. Leave the flat variant disabled.
- [x] Reuse one standalone graph and allocation for eight acceptance lengths. Check every draft ID, negative expert scores, tied maxima and neighboring high token IDs.
- [x] Record [quantized dispatch and fused Markov counts](results/npu/short-checks.json). These probes use existing DSP kernels.
- [x] Package the [short tests](NPU-PLAN.md#short-device-checks) and an offline evidence checker.
- [ ] Integrate the greedy prefix result with live sampling and state rollback. Verify the full vocabulary, EOS and variable draft lengths before enabling it.
- [ ] Keep upstream proposals separate. The CCA graph needs intermediate agreement with the original graph. The router needs broader tie tests and a matched timing comparison. No new upstream pull request was submitted.
- [ ] Full standalone model execution, independent zero-fallback audit, sustained throughput and energy per token remain open.

## Numerical investigation

- [x] Reproduce long token 2 with all 1,802 input IDs matched. Identify Q6_K scale rounding at embedding lookup. Compare two [precision policies](results/npu/precision.csv) and retain the standard policy.
- [x] Audit sampled Q4_K, Q6_K and Q8_0 codes, compare serial accumulator controls and exercise direct masked attention.
- [x] Trace layer-zero updates at lengths 29–39 and force [all eight acceptance lengths](results/npu/rollback.csv) through both live TiDAR paths on the sequence prompt.
- [ ] Validate the revised flat-table cleanup on device in a separate investigation. The full-model attempt crashed during shutdown. [Evidence and outstanding checks](NPU-CORRECTNESS-RESULTS.md)
- [ ] Resolve the ranking changes, test EOS and held-out prompts, and reach 42/42 against the frozen CPU reference. No new policy was promoted.

## Layer-zero projection replay

- [x] Compare [scaling, RMS normalization and Q/K/V](NPU-LAYER0.md) at widths 1, 8 and 16. Separate mathematical dot-product error from CPU runtime agreement.
- [x] Exercise HMX and HVX on cancellation and midpoint sums. The internal accumulator width remains unknown.
- [x] Build two private HVX reductions and test the FP32 version on 64 held-out rows. [Aggregate results](results/npu/layer0.json)
- [ ] Reduce temporary storage and test whether a layer substitution improves the actual ranking margins. The prototype remains isolated. No change to the 23/42 control score.
