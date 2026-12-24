# ZAYA 1.5 Diffusion on Snapdragon X2

Research plan • 23 December 2026 • ASUS Zenbook A16 UX3607OA • X2 Elite Extreme • 48 GB • Omarchy ARM64

**Progress** — [First A16 runs](results/README.md) completed on four lower-frequency cores for thermal headroom. Ordinary decoding is the current default. Resolve the three raw mismatches before the timed benchmark.

**Decision to make** — Can the A16 finish a single user's coding requests faster with ZAYA's built-in draft heads while preserving greedy output? Ship a reproducible CPU comparison first. A measured slowdown with a clear explanation is a useful result.

[Zyphra's model card](https://huggingface.co/Zyphra/ZAYA1.5-8B-Diffusion) reports 8.8B base parameters plus 0.67B in draft heads. Its 3.2 committed tokens per pass is a workload-specific result. If an ordinary step costs 40 ms and a speculative cycle commits 3.2 tokens, the entire cycle must take less than 128 ms to win. Substitute measured A16 numbers for both assumptions.

## 1. Qualify the runtime and weights

- [x] Inspect the local OpenCL lab stock checkout at `5ceda6d`. Its `conversion/zaya1.py` lines 81–83 discard both diffusion tensor families. Keep that tree intact.
- [x] Review [llama.cpp PR #35031](https://github.com/ggml-org/llama.cpp/pull/35031) and [its proposed changes](https://github.com/ggml-org/llama.cpp/pull/35031/files). The PR was open at planning time. Its author expects two-forward to suit CPUs. Test both modes.
- [x] Pin the [reviewed PR revision](https://github.com/ggml-org/llama.cpp/commit/2aefca1ff323eda6bf667344c5b63e90704ae706) at `2aefca1ff323eda6bf667344c5b63e90704ae706`.
- [x] Use an isolated checkout. Confirm the converter, server flags and tensor names at that SHA. Keep a patch file for any ARM64 fixes.
- [x] Inspect the official Q4_K_M header. [Results and reproduction](README.md#check-the-weights) show that all three draft tensors and block-size metadata are absent.
- [ ] Check any alternative conversion for the required names, tensor shapes and types before running it.
- [x] Recheck storage immediately before conversion. Allow about 18 GiB each for BF16 source and intermediate plus quantized output, caches and scratch. Plan for 55 GiB of working space above a 20 GiB reserve. Verify actual sizes before starting.
- [x] Convert the [pinned original checkpoint](https://huggingface.co/Zyphra/ZAYA1.5-8B-Diffusion/tree/78515d407392a24f39c3791254ec3e149de85153) with the pinned converter, quantize to Q4_K_M with the matching build and recheck both headers. Record source revision, hashes, per-head precision and chat template. Preserve higher precision heads initially where supported.

## 2. Establish a matched CPU comparison

Use the [X2 lab guard](https://github.com/JLuethe/snapdragon-x2-hexengine-lab/blob/main/scripts/guard.py) for hardware runs. Check AC, telemetry, disk and temperature below 58°C before starting. Sample every 0.2 s, stop unattended runs at 75°C, run one heavy job at a time and investigate any thermal or hardware stop before retrying.

- [ ] Build Release CPU-only llama-server with native ARM optimizations. Record CMake cache, compiler, runtime SHA, CPU affinity and backend logs. Verify no unintended accelerator offload. Run the relevant upstream tests.
- [ ] Use one binary and one head-complete file throughout. Start with 12 CPU threads, one server slot, 4096 context, loopback only and no GPU layers. Verify CPU topology before pinning. Keep batch, microbatch, KV types, attention, sampling and template identical.
- [x] Capture server help and confirm the proposed switches below. Run one row at a time with the common settings `-m MODEL.gguf -ngl 0 -t 12 -c 4096 -np 1 --host 127.0.0.1`. Both modes accepted drafts in the four-thread tests.

| Mode | Additional server flags | What to confirm |
| --- | --- | --- |
| Ordinary autoregressive | `--spec-type none` | No draft work |
| Two-forward | `--spec-type draft-tidar --spec-draft-n-max 7` | Separate draft and verification, correct cache rollback |
| Single-forward | `--spec-type draft-tidar-sf --spec-draft-n-max 7` | Combined verification and masked draft, active Markov head |

Use the server for all three. A model load or a standard llama-bench score alone cannot demonstrate speculation. Require nonzero draft counts and evidence of verification. Instrument the server if counters are missing.

## 3. Prove correctness before timing

- [ ] Freeze rendered prompts and input token IDs. Disable prompt reuse for independent requests. Run greedy decoding with penalties disabled, fixed seed, identical stop rules and one request at a time. Check ordinary decoding twice for determinism.
- [ ] Compare generated token IDs and stop reasons for short prose, Python completion, JSON, repeated text, early EOS and a long prompt. Exercise output limits 1, 7, 8, 15, 16, 17 and 128 on a continuing prompt. Include back-to-back unrelated requests to catch stale cache state.
- [ ] Save the first divergence, prefix, top logits, draft IDs, accepted length and cache position. Replay from a fresh context and separate numerical ties from state errors. Exclude unresolved mismatches from speed claims. Greedy agreement alone does not validate sampled decoding.

## 4. Measure useful speed

- [ ] Pilot three prompts at 128 output tokens. If both modes work, freeze 12 prompts across code completion, bug fixing, structured tool arguments and prose, with short and roughly 2K-token inputs. Reserve four prompts for final validation. Cap outputs at 256 tokens and record actual length.
- [ ] Warm each mode separately. Run three paired rounds in rotating orders ABC, BCA, CAB. Reset prompt state, keep weights warm and record cold startup separately. Save raw timings for every request. Report median paired speedup, spread and wins by task. Repeat close results in reverse order.
- [ ] Measure time to first token, total request time, decode tokens/s, peak RSS, swap activity, temperature and energy per output token if reliable counters exist. Record draft tokens proposed and accepted, committed tokens per cycle including target tokens, cycle time and time in draft, verification, sampling and cache maintenance. Measure single-forward shared work once.
- [ ] Compare complete cycle time divided by committed tokens with ordinary decode time per token. Check whether faster decode actually reduces end-to-end time. Report short and long prompts separately.

**Proposed decision rule** — Recommend a default only with matching greedy results, at least 15% median paired decode improvement on held-out workloads, lower median total latency and no swap pressure or thermal stops. If gains depend on output length, publish a workload-specific recommendation. Keep ordinary decoding available.

## 5. Optimize only the measured bottleneck

| Finding | Next experiment |
| --- | --- |
| Low acceptance | Inspect template, head precision and draft length. Test 3 versus 7 where supported. |
| Expensive CPU verification | Compare 6, 12 and 18 threads with fixed placement. Retune the ordinary baseline too. Profile expert routing and batch sizes. |
| Markov projection dominates | Replay captured matrix shapes on Hexagon v81 using the [HexEngine lab](https://github.com/JLuethe/snapdragon-x2-hexengine-lab). Include dispatch, transfers and synchronization. Check logits and acceptance before porting. |
| Attention or cache work dominates | Profile masking, rollback and buffer reuse. Use [Dory](https://github.com/JLuethe/X2-NVIDIA-Nemotron-Labs-Dory2.0) graph reuse experiments as a reference. |
| Large GPU-friendly kernels dominate | Use the [OpenCL lab](https://github.com/JLuethe/snapdragon-x2-opencl-lab) for a bounded replay with CPU reference outputs. |

Estimate the best possible gain from eliminating the measured stage before writing an accelerator backend. Integrate only if a replay including overhead beats CPU and leaves enough room to improve the full request. Repeat the same correctness and held-out tests after every change.

## Deliverables

1. A pinned build and model manifest, header checker and guarded launch scripts.
2. A repeatable request driver, frozen prompt set, token comparison report and raw per-request measurements.
3. A three-mode results table with acceptance, timing breakdown, memory and temperature. Include a minimal reproducer for any runtime issue.
4. A recommended A16 command for the winning workload, or an explanation of why ordinary decoding remains preferable.
