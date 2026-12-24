# Fused HVX projection experiment

**Live layer-zero substitution is verified. The autoregressive candidate regressed on five requests.** After a clean boot the guarded HTP0 ADD check matched 1,024 elements. These runs use standard buffer packing. CPU, hybrid and standard resident defaults are unchanged.

[Aggregate errors](results/npu/fused-isolated.json) · [HVX source](scripts/npu/fused-qkv.inc) · [Earlier arithmetic experiments](NPU-LAYER0.md)

## Two-forward TiDAR

**All 120 Q/K/V projections dispatched through the custom path in a live 40-layer trace.** Every layer and role had 50 timed HTP0 events. The four prompts exercised widths 1 through 9, 16, 25, 29, 32 and 128. This establishes custom projection execution for those graphs. It does not certify zero CPU fallback across the model or correct final predictions.

The table shows first differing token positions on four short requests. A check indicates agreement through that probe's end. Separate 14-request runs cover the full token limits and EOS. Every row uses ordinary weight packing. A layer count of zero denotes the standard control.

| Layers | Timed custom projections | Sequence (15) | JSON (6) | Repeat (8) | Long (7) |
|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 11 | 4 | 6 | 5 |
| 1 | 156 | 11 | 4 | ✓ | 5 |
| 4 | 612 | ✓ | 2 | ✓ | 5 |
| 10 | 1,560 | ✓ | 4 | ✓ | 5 |
| 20 | 3,000 | ✓ | 1 | ✓ | 5 |
| 40 | 6,000 | ✓ | 1 | ✓ | 5 |

The four-layer and forty-layer candidates each recovered all five failing sequence limits and repeat-48, moving from 6/14 to 12/14. JSON diverged earlier at tokens 2 and 1 respectively. Long remained unresolved at token 5. Candidates advanced only in this mode when they retained previously matching probes. The earlier JSON divergence remains a risk even though JSON already failed. No candidate replaces a default.

A separate manual four-layer run reproduced all four short token streams, stopping reasons and 612 timed projection calls. It accepted 12 of 60 proposed tokens. This repeat covered the short probe only.

The control accepted 242 of 1,024 draft tokens. The four-layer and forty-layer trials accepted 183/874 and 197/785 respectively. Different generated histories and stopping points change draft totals. These are observations from the accuracy runs. No speedup claim follows.

## Single-forward TiDAR

| Layers | Timed custom projections | Sequence (15) | JSON (6) | Repeat (8) | Long (7) |
|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 11 | 4 | 6 | 5 |
| 1 | 123 | 11 | 4 | 6 | 5 |
| 4 | 468 | ✓ | 2 | ✓ | 5 |
| 10 | 1,200 | ✓ | 4 | ✓ | 5 |
| 20 | 2,400 | ✓ | 1 | ✓ | 5 |
| 40 | 4,800 | ✓ | 1 | ✓ | 5 |

The 40-layer trace covered 40 invocations of each of 120 projections. The single-forward control exercised speculative decoding and reproduced the historical 6/14 score. The 40-layer full suite improved to 12/14, recovering repeat-48 and all five sequence limits that failed. JSON diverged at token 1 and long at token 5. Draft counts were 216 accepted out of 1,118 proposed for the control and 180/817 for the candidate.

## Interpretation and next check

The four-layer two-forward candidate is a useful starting point for further diagnostics. It matched the 40-layer score with less latency on the long prompt. Both TiDAR modes still fail CPU agreement. No single configuration has passed the 42-request release gate. Keep the experimental launcher opt-in. Next capture the first JSON logits on identical histories with standard, four- and forty-layer selection, then compare the long prompt through the fifth token. Check route changes and state before attributing a token switch to the dot product.

## Live autoregressive results

[Timed calls and request-level comparisons](results/npu/fused-predictions.json) are from separate traced and untraced trials. The 15-token sequence probe stopped at EOS on the control and Q/K candidate. Full suites compared uncached greedy token IDs and stopping reasons.

| Layer zero | Timed custom calls on sequence | First sequence difference | Full matches | First difference on JSON / repeat / long |
|---|---:|---:|---:|---|
| Standard | 0 | None | 11/14 | 4 / 6 / 2 |
| Q/K/V | 45 | 11 | 6/14 | 4 / 34 / 5 |
| V only | 15 | 11 | Untested | Untested |
| Q/K only | 24 | None | 11/14 | 4 / 6 / 5 |

At four layers the short Q/K probe had 400 timed calls. Q and K separately had 200 each. All three failed at sequence token 11, so autoregressive expansion stopped there. Selecting V alone at layer zero was sufficient to reproduce the regression. It does not establish that V arithmetic alone caused it. Selection also changes fusion and precision lowering around the shared normalization.

Use `--fused-roles qk`, `--fused-roles v` or individual letters with the paired host build for ablations. Unselected projections keep their standard solver. The default experimental selection is `qkv`. For the sequence trace replace `--fused-probe` with `--raw-sequence --tokens 15 --trace`.

## What changed

Each selected Q, K or V matrix multiplication now has a dedicated dispatch path. Eight HVX workers split the output rows. Each worker copies up to eight FP32 input vectors into VTCM, finds the absolute maximum per 256 coordinates, rounds onto the CPU-style Q8_K grid, then multiplies against decoded original Q4_K or Q6_K rows with a balanced FP32 reduction. A zero block stays zero. Quantization runs inside each projection and repeats across workers. The three projections are separate calls.

The earlier diagnostic materialized 2 × 2,048 × 1,536 FP32 elements across decoded weights and products, or 24 MiB. The fused path reserves 720 KiB of explicit VTCM scratch across all eight workers, reused for each tile and projection.

| Per worker | KiB |
|---|---:|
| Activation tile | 64 |
| Decoded row | 8 |
| Compressed rows including padding | 14 |
| Output tile | 4 |
| Total | 90 |

These are buffer sizes from the implementation. They exclude the runtime's other allocations, registers and spills. Whole-process peak memory and bandwidth savings remain unmeasured.

## Evidence and boundaries

The isolated replay repeats one CPU-normalized input at widths 1, 8 and 16. Each of nine projections had a matching HTP0 profile event with positive cycles. Worst relative L2 was 1.251e-7 or lower. Maximum absolute error was 3.815e-6 or lower. The replay disables graph lowering and fusion. The host profile label identifies the custom dispatch, and the device implementation uses HVX. This test provides no HMX utilization measurement or end-to-end speed estimate.

The opt-in host plugin preserves flat weights and protects the selected projections and normalized inputs from FP16 lowering. GGUF inspection found 100 Q4_K and 20 Q6_K projections across 40 layers. Archived standard sequence traces passed the shape and placement checks for 12 autoregressive, seven two-forward and five single-forward transformer passes. Those traces only validate the selection rules.

The archived 14-request comparisons reproduced 11/14 autoregressive and 6/14 in each TiDAR mode. The short probe covers JSON at token 4, repeat at 6, long at 2 or 5 and speculative sequence at 11. It compares raw token IDs and stop reasons. Short prefix agreement cannot establish a full pass.

## Reproduction

Use the existing pinned SDK, v81 objects, single-attempt plugin build, instrumented server and original Q4_K_M TiDAR GGUF. Keep the printed private output directories in shell variables. Run one guarded command at a time. Stop on any hardware error.

```bash
guard=(python3 ../snapdragon-x2-hexengine-lab/scripts/guard.py --monitor-memory --stop-c 75 --growth-gib 1 --seconds 90 -- taskset -c 0-3)
"${guard[@]}" python3 scripts/npu/fused_build.py
# Set paired to the printed directory.
"${guard[@]}" python3 scripts/npu/fused_host.py "$paired"
scripts/npu/layer0.sh cpu
# Set cpu to the printed CPU directory.
scripts/npu/layer0.sh hmx "$cpu" "$paired"
# Set replay to the printed device directory. The paired build overrides the HMX preference.
python3 -m scripts.npu.fused_report --isolated "$cpu" "$replay"
python3 -m unittest discover -s tests
```

## Offline allocation replay

The [host harness](scripts/npu/packing.cpp) uses the paired build's selector, allocation sizing and first-fit planner. It reads only GGUF metadata and reconstructs creation order from the successful standard trace. Each synthetic MUL_MAT is checked against the exact expected weight names. All 1,166 tensors participated. Selection matched 0, 3, 12, 30, 60 and 120 weights at the control and five stages. MUL_MAT_ID selected none.

The default replay matched all seven recorded static weight allocation sizes in order. The [alternate plans](results/npu/packing.json) are estimates including the guard page and DMA64 rounding. They exclude KV, compute buffers and the queue.

| Packing target (MiB) | Weight buffers | Largest (MiB) | Total (MiB) |
|---:|---:|---:|---:|
| 1,024 | 7 | 994 | 6,656 |
| 512 | 16 | 546 | 6,666 |
| 546 | 14 | 546 | 6,672 |
| 576 | 13 | 576 | 6,672 |
| 640 | 13 | 578 | 6,672 |

The 512 MiB plan avoids the failed 922 MiB allocation. The 570,431,872-byte TiDAR output tensor stays intact and occupies a 546 MiB allocation with padding. Smaller individual requests increase the number of maps and do not reduce total weight memory. The replay used no device. A subsequent [live check](NPU-BLOCKERS.md#fused-projection-control) confirmed the 16 allocation sizes but stopped at a 398 MiB FastRPC mapping.

With the private map-standard log and paired build available, reproduce the estimates from the repository root using the guard array above.

```bash
"${guard[@]}" python3 -m scripts.npu.packing "$paired"
```

## Live validation gates

The [mapping failure](NPU-BLOCKERS.md#fused-projection-control) cleared after reboot. Stop on any recurrence. The optional `--small-buffers` experiment targets 512 MiB static packing. Oversized single tensors remain possible. More mappings may be required and total weight bytes stay unchanged. Apply the same setting to control and candidate.

1. Require a clean strict control, zero FastRPC references before and after, complete responses and normal teardown.
2. Test the first layer. Require matching scheduled and positive-cycle custom events by layer, role, width and count. Reject CPU compute, incomplete graphs, wrong weight formats and invalid strides. Inspect the first token differences before expanding.
3. Advance one stage at a time through 4, 10, 20 and 40 layers. Stop for any new regression or hardware failure. Repeat with both TiDAR modes. Keep each output name unique.
4. For candidates that pass, replace `--fused-probe` with `--raw` for all 14 requests. This separate uninstrumented comparison provides no dispatch evidence. Retain the traced probe alongside it.

For the TiDAR tables use `--mode draft-tidar` or `--mode draft-tidar-sf` and select the layer count shown. Use the same mode for both the traced probe and full raw suite. Example candidate command after a successful matched control. For the control omit both paired-build options and use a separate trial name.

```bash
python3 scripts/npu/run.py candidate-1-none --target resident --strict --sampling --layout --math fp16 \
    --mode none --fused-probe --fused-dir "$paired" --fused-layers 1
python3 -m scripts.npu.fused_report candidate-1-none
```

Pass all completed trial names together when exporting the final aggregate. Keep SDK files, private builds, traces and prompt data local.

### Reading a full-suite result

Include one standard raw control per decoding mode and buffer setting in the same report command as the raw candidates. For a smaller-buffer control use the same strict options as the candidate with `--small-buffers --raw` and omit `--fused-dir` and `--fused-layers`. The report rejects missing or ambiguous controls. A short probe cannot stand in for a full control.

The `vs_archive` comparison tracks the 19 [previous failures](results/npu/raw.csv) across 42 requests. The `vs_control` comparison isolates changes against the supplied control. Each lists recovered, newly regressed and unresolved requests, plus unresolved cases that diverged earlier. Review both comparisons even if the total number of matches is unchanged. Recovery requires matching the entire CPU token stream and stop reason at the original limit.

## Terminal chat

From a prepared checkout with the local paired build, run `ZAYA_CHAT_BUILD="$paired" ./run-zaya --chat`. For a reusable local default, set `local/npu/chat-build` to a symlink to the paired directory. The tested Zenbook already has that link. The paired binaries remain local.

The chat launcher uses the same strict resident path with four custom Q/K/V layers, two-forward TiDAR and greedy sampling. It starts a loopback server on a temporary port and streams the replies in the terminal. No SSH port forwarding is needed. Each request sends the conversation again with prompt caching disabled. The context is 4,096 tokens and replies are capped at 512 tokens. Type `/new` for a fresh conversation, or `/quit` to stop. Temporary logs are removed on normal exit. The terminal scrollback can retain messages.

The existing AC, memory, storage and 75 °C guards apply. The session ends after two hours. If another guarded process holds the lab lock, close that session before launching chat. Stop on any FastRPC failure. A multi-turn smoke test recalled a previously supplied word, but the model also answered 2 + 3 incorrectly in both a fresh conversation and after a reset.
