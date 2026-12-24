# Open engineering issues

## Fused projection control

The standard single-attempt control failed to map 966,787,072 bytes during startup. Kernel and host logs agree. The server aborted before any timed DSP operation or response. FastRPC references returned to zero. The guard recorded 54.3 °C peak in 10.21 seconds. A previous [successful run](results/npu/mapping.json) mapped this size three times. The cause remains open. Hardware trials stopped without retry.

The separately authorized [512 MiB recovery check](results/npu/recovery.json) also stopped during startup. All 16 weight allocations matched the [offline plan](results/npu/packing.json). FastRPC mapped 450, 430 and 400 MiB, then rejected 398 MiB. The kernel confirmed the failure. The guard recorded 55.6 °C in 11.01 seconds. FastRPC references returned to zero. No timed DSP operation or prediction was recorded. Testing stopped until the next reboot.

This rules out the 922 MiB request as a necessary condition for failure. It leaves the mapping lifetime and available device address space unresolved. After reboot and access restoration the guarded ADD check and standard packing control succeeded. The original cause is still open. See [live results](NPU-FUSED.md). Reproduce the aggregate locally with `python3 -m scripts.npu.recovery_report` without opening FastRPC.

## Existing issues

1. **Raw output agreement.** Short chat probes pass. Raw greedy sequences can diverge. Force the same token history on CPU and HTP0 and capture logit margins immediately before each first mismatch. Compare single-token and batched verification with identical state. Separate first differing router ID, CCA state, KV row and vocabulary ranking. Check exact EOS and prefix-length cases before optimizing further.
2. **Arithmetic.** The first major one-block error occurs in W8A8 on the Q6_K value projection. Removing FWHT improves V but leaves the attention projection wrong. The selected FP16 policy avoids the large error. Reproduce with isolated Q6_K and Q4_K matrices and check packing, row alignment, scale interpretation and accumulation. The precise underlying kernel defect is unproven.
3. **Rollback.** Legacy CPU ARANGE and repeated token 38 disappear together after the device scan change. Inspect index and saved-state contents at partial rejection boundaries. Test each accepted prefix length 0–7, including context rollover.
4. **Proof boundary.** Strict graph and sampler checks cover scheduled computation and ordinary backend selection. Inspect candidate handling, direct host loops and CPU library calls separately. Host code still compares IDs and orchestrates verification. Record per-request proof for other graph shapes. Avoid claims about all requests.
5. **Performance.** Small MoE batches are expensive on HMX. The experimental vector preference reduces their measured cost. Control queue instrumentation in the next matched profile. Investigate the large first ordinary decode submission, memory remapping and context-specific overhead. Add counters before changing memory policy.
6. **Safety and telemetry.** The full CPU trial stopped at 76 °C with a 75 °C limit. Its five completed requests remain local. Do not automatically repeat. Keep AC, memory pressure monitoring, storage reserve and thermal protection in force. No kernel, firmware or host-wide performance settings changed. No reliable energy or physical bandwidth data is available.

## Hardware stop on 23 December 2026

A new single-step convolution experiment stopped during initialization. FastRPC could not map a 1,042,284,544-byte buffer. The kernel reported the matching mapping failure. The host library threw and the server exited with SIGABRT. There were zero profiled DSP operations and no output tokens for this trial. Sampled peak was 55.4 °C. The FastRPC module reference count returned to zero. No system settings changed and no further DSP launch was attempted before reboot.

The pinned backend itself attempted the same mapping a second time after 100 ms. The [isolated generator](scripts/npu/plugin.py) removes that branch. The standard, queue and expert ARM64 plugins compiled with one mapping call each. The experimental launcher checks a marker and rejects the older binaries. The rebuilt plugins subsequently passed [short post-reboot hardware tests](NPU-PROGRESS.md#post-reboot-validation). This change prevents an automatic retry. The original mapping failure remains unresolved. The historical CPU and projection-only installations are untouched.

The immediately preceding negative sampler test deliberately caused exit 78. A connection to the subsequent mapping failure is unproven. Inspect device address-space usage, PRIME mapping lifetime, session teardown after early exit and allocation history before resuming. Start with an isolated small-buffer diagnostic when hardware work resumes. A zero module reference count cannot exclude stale resources.

A separate CPU full-model comparison was stopped on memory pressure at 10.57% before generation. It was not repeated. The independent small CPU graph matched all 5,120 synthetic outputs. Do not infer model-level accuracy, DSP support or timing from the synthetic test.

## After the short checks

The paired graph now runs after reboot. The mapping failure remains historical evidence. The highest priority is still the first incremental state difference at layer zero. Compare identical input rows through the original convolution and attention path, preserving fused output types and checking whether the same row changes with batch width. Keep the rank-preserving variant isolated until the intermediate tensors agree. Live TiDAR acceptance still uses host control.

## Flat input experiment stopped during teardown

The experimental extra Q6_K lookup table passed standalone tests. The full server returned two tokens and exited with SIGSEGV in Hexagon peer flushing from a scheduler cleanup synchronization added by this experiment. Peak sampled temperature was 55.6 °C and module references returned to zero. No further device run was made. Removed the late synchronization and verified the [CPU-only cleanup test](scripts/npu/cleanup.sh). Hardware validation of the fix is pending. The normal launcher does not enable this table. See [numerical results](NPU-CORRECTNESS-RESULTS.md).
