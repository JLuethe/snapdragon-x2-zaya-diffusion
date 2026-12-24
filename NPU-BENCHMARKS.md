# A16 measurement record

The rebuilt single-attempt plugins passed [five post-reboot probes](NPU-PROGRESS.md#post-reboot-validation). The original mapping failure remains unexplained. Throughput measurements predate the rebuild.

Snapdragon X2 Elite Extreme, Linux ARM64, 48 GB shared memory. The earlier [projection-only results](results/hexagon-timing) and [consistency suite](results/hexagon-consistent) are preserved separately. These are exploratory Q4_K_M measurements. The 12 performance cores remain the fastest tested configuration.

## Fused HVX projection checks

[Accuracy and guard data](results/npu/fused-predictions.json) cover 27 post-reboot trials. Peak sampled temperature was 64.8 °C and the longest trial lasted 58.44 seconds. FastRPC references were zero before and after every trial. The times below are single observations from the untraced 14-request suites on the 1,801-token prompt with a 48-token generation limit. Output histories differ. Use these to assess the cost of the experiment, not to estimate sustained performance.

| Mode | Custom Q/K/V layers | Exact CPU matches | Long request (s) |
|---|---:|---:|---:|
| Two-forward | 0 | 6/14 | 7.90 |
| Two-forward | 4 | 12/14 | 11.35 |
| Two-forward | 40 | 12/14 | 19.63 |
| Single-forward | 0 | 6/14 | 6.61 |
| Single-forward | 40 | 12/14 | 16.03 |

[Separate device traces](NPU-FUSED.md) verify dispatch. Ordinary generation lost five matches when using custom Q/K/V at layer zero. No defaults changed.

## Matched chat requests

The [trial summary](results/npu/benchmarks.csv) includes temperature, CPU consumption, RSS, acceptance and committed tokens. [Individual samples](results/npu/samples.json) contain the output IDs. The three [fixed chat inputs](results/chat/inputs.json) have 45, 52 and 41 tokens. Greedy decode stops at EOS or 32 tokens. No prompt reuse. One server per configuration. CPU and one-block runs used two passes. The remaining rows use one pass. Every row matched the four-core CPU IDs and stops for these cases.

| Execution | Prompt tok/s | Decode tok/s | First token ms | Total ms | CPU cores | Peak °C |
|---|---:|---:|---:|---:|---:|---:|
| CPU 0–3 | 108.35 | 35.50 | 416 | 1254 | 3.94 | 40.1 |
| CPU 6–17 | 457.05 | 72.06 | 99 | 514 | 11.28 | 61.7 |
| CPU 0–17 | — | — | — | — | — | 76.0 |
| One HTP block | 108.75 | 35.52 | 415 | 1256 | 3.82 | 40.5 |
| Projection only, two-forward | 104.50 | 13.42 | 444 | 2354 | 3.83 | 45.1 |
| Projection only, single-forward | 104.28 | 12.02 | 436 | 2561 | 3.85 | 45.9 |
| Strict ordinary | 282.03 | 28.22 | 161 | 1260 | .95 | 39.5 |
| Strict two-forward | 211.15 | 17.21 | 200 | 1498 | .96 | 41.3 |
| Strict single-forward | 207.40 | 19.38 | 201 | 1376 | .82 | 58.5 |
| Expert policy, ordinary | 282.36 | 28.26 | 161 | 1257 | .95 | 41.1 |
| Expert policy, two-forward | 209.19 | 19.60 | 201 | 1242 | .95 | 58.5 |
| Expert policy, single-forward | 208.07 | 22.40 | 201 | 1165 | .92 | 51.3 |

The full CPU run hit the 75 °C guard after five requests at 16.41 seconds. It was stopped and excluded. No retry. All other rates and latencies are per-request medians. Server rates come from llama.cpp timings. Wall time starts before the streaming HTTP request, excludes startup and includes the first request's cold effects. First token means the first event carrying token IDs. CPU cores are process user plus system time divided by request wall time. Peak temperature is the guard's maximum sensor sample over the entire trial.

Two-forward accepted 63/107 drafts and single-forward 61/106 under both strict solver policies. Median reported commits per verification cycle were 5.17 and 4.83. The server computes one plus accepted tokens divided by verification steps. Blocking queue reads gave ordinary decode 27.48 tok/s at .37 cores, two-forward 17.01 at .50 and single-forward 19.16 at .31. These short runs cannot establish a stable speedup or energy savings.

## Separate hardware probes

Totals for eight prompt IDs and nine generated IDs. Scheduler debug level 2, DSP profiling, per-split synchronization and host queue instrumentation perturb the timings. Do not add these overlapping intervals.

| Path | HMX-labelled ms | HVX-labelled ms | Other kernel ms | DSP batches | Successful writes / reads | Write µs | Logical input bytes | Prepare / submit / sync ms |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Ordinary | 46.76 | 125.94 | 38.42 | 18 | 18 / 18 | 53 | 8616 | .02 / 447.70 / 264.91 |
| Two-forward | 604.23 | 31.06 | 205.10 | 31 | 31 / 31 | 109 | 52488 | 7.56 / 100.24 / 899.32 |
| Single-forward | 544.57 | 14.92 | 153.42 | 22 | 22 / 22 | 73 | 60632 | 4.93 / 74.35 / 751.35 |

[Hardware records](results/npu/profiles.json) separate positive-cycle events, OPBATCH totals, successful queue calls and nonzero poll returns. HMX kernels can also use HVX workers. Only explicit kernel prefixes are attributed. Logical input bytes count scheduled copies, excluding hidden DMA and weight traffic. Preparation includes waits. Queue reads can include device execution. Busy-poll logging itself adds overhead. Queue calls are a partial FastRPC measurement. Transport-only cost, true DRAM bandwidth, whole-system RAM and energy per token remain unmeasured. Linux server VmHWM excludes device allocations.

In the single-forward probe all 480 expert operations changed from HMX to HVX with the alternate policy. Summed expert time was 381.86 ms in the queue-instrumented control and 239.68 ms in the expert run without queue logging. The separate unprofiled trials above are the cleaner comparison.

## Raw completion regression gate

[All 84 comparisons](results/npu/raw.csv) use the same 14 requests as the existing raw suite, including repeated output limits on one prompt. Zero means identical IDs and stop reason. A positive number is the first differing token, counted from one. The final two columns compare to the fresh four-core CPU and to ordinary decoding under the same device policy.

| Runtime | Ordinary vs CPU | Two-forward vs CPU | Single-forward vs CPU | Each TiDAR vs own ordinary |
|---|---:|---:|---:|---:|
| Standard solver, standard-* | 11/14 | 6/14 | 6/14 | 6/14 |
| Experimental solver, raw-* | 10/14 | 5/14 | 5/14 | 6/14 |

Both sides used 128-token microbatches, context checkpoints disabled, four cores, greedy requests and the original weights. CPU sampled on the host. Strict device trials used backend selection. The reference itself matched 11/14 archived CPU outputs. The archive used different server settings. These comparisons test exact reproducibility, not answer quality.

Standard ordinary diverged on JSON at token 4, repetition at 6 and the long prompt at 2. The alternate solver also diverged on prose at 1. Both TiDAR modes differed from ordinary at token 11 for five limits of the sequence prompt. These five are one shared failure boundary. The short chat benchmark misses it. Neither solver passes the raw gate.

## Short functional checks

| Isolated change | Control | Exact token and stop matches | CPU matches | Guard elapsed | Peak sampled temperature |
|---|---|---:|---:|---:|---:|
| Direct expert ARGMAX | Standard two-forward TiDAR | 14/14 | 6/14 | 47.64 s | 43.2 °C |
| Paired CCA with original add ranks | Standard autoregressive | 14/14 | 11/14 | 25.02 s | 41.8 °C |

These are separate workloads. Times include startup and shutdown. Both ended with zero FastRPC module references. The standalone verification fixture took 0.20 s under the guard with a 41.8 °C sampled peak. AC operation with a full battery and no exposed powercap energy counter provided no reliable joules per token. No sustained test was attempted.

The [profile summaries](results/npu/short-checks.json) cover separate instrumented sequence probes. The router trial recorded 280 direct 16-way selections, 360 HMX and 60 HVX Q4_K expert calls, 120 HMX and 20 HVX Q6_K expert calls, three HMX Q8_0 products and 21 fused HVX F16 multiply-adds. The shaped convolution trial recorded 440 paired HVX products over 11 incremental steps in 40 blocks. These counts establish dispatch for those shapes. They do not establish a speedup.
