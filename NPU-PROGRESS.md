# Engineering checklist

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
- [x] Investigate the [FastRPC mapping stop](NPU-BLOCKERS.md#hardware-stop-on-23-december-2026) and compile single-attempt host plugins. No further DSP run.
- [ ] Resolve mapping lifetime and memory pressure. Validate the rebuilt host libraries, then measure CCA on device only after safety checks. Capture matched incremental states for the raw boundaries before promoting any experimental dispatch.

## Pre-reboot handoff · 23 December 2026

The server was stopped and the FastRPC module reference count was zero. All 16 offline tests passed. The [benchmark tables](NPU-BENCHMARKS.md) describe the earlier host plugins. The single-attempt replacements compiled, and the paired convolution passed 5,120 synthetic CPU checks. Neither result establishes device readiness.

### Resume after reboot

1. Confirm AC power, available memory, memory pressure, thermal headroom, the storage reserve and idle FastRPC references. Keep the lab guard active for every hardware test.
2. Review the [mapping failure](NPU-BLOCKERS.md#hardware-stop-on-23-december-2026). Start with one isolated small-buffer mapping and teardown diagnostic. Check the return status and reference count before loading weights. Stop on any failure. A reboot alone does not establish that the issue is fixed.
3. Validate the standard single-attempt plugin before trying either optimization. Compare the nine-token ordinary probe to the [saved IDs and device counters](results/npu/profiles.json), then check both TiDAR paths separately.
4. Investigate the [raw differences](results/npu/raw.csv) using incremental captures at sequence token 11 and long-prompt token 2. Keep the expert policy and paired convolution experimental until they pass independent correctness checks.
