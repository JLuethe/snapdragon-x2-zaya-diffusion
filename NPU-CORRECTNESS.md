# ZAYA numerical correctness plan

[Measured results and reproduction commands](NPU-CORRECTNESS-RESULTS.md)

The release target is exact greedy token IDs and stop reasons on 14 pinned requests in each of three Hexagon modes. This checks reproducibility against ordinary CPU decoding. It cannot establish factual accuracy or agreement on unseen prompts.

## Starting evidence

[Raw comparisons](results/npu/raw.csv) give the first differing output token, numbered from one. Five sequence limits expose the same token-11 failure. Treat them as one diagnostic case and keep all five for regression.

| Mode | Matches | Sequence | JSON | Repetition | Long prompt |
|---|---:|---:|---:|---:|---:|
| Ordinary | 11/14 | Matches | 4 | 6 | 2 |
| Two-forward TiDAR | 6/14 | 11 | 4 | 6 | 5 |
| Single-forward TiDAR | 6/14 | 11 | 4 | 6 | 5 |

Use two independent investigations. Start with long token 2 against CPU because it fails without speculation. In parallel analysis of saved data, use sequence token 11 to isolate differences between ordinary and two-forward execution. Run device trials sequentially. A fix for one may leave the other unchanged.

## Controls for every experiment

- Pin the Q4_K_M [checksum](results/SHA256SUMS), tokenizer, llama.cpp revision, backend build, solver policy, prompt IDs, positions, attention mask, cache settings, 128-token microbatch, greedy sampling and output limit. Use the matched four-core ordinary CPU control. Keep historical CPU outputs and optional CPU workarounds separate.
- Save an uninstrumented control first. Force the same CPU token prefix up to the disputed prediction for numerical comparisons. Compare free-running output separately. Never compare logits from different histories.
- Record shape, dtype, byte strides, offsets, selected kernel, batch row, maximum absolute error, relative L2 and top-two logit margin. For zero-norm references report absolute error. Compare indices and copies exactly. Establish floating-point tolerance per operation from repeat controls and the reference arithmetic before evaluating a fix.
- Reject captures that change the control IDs, stop, acceptance, dispatch or fusion. Capture indices before dispatch and persistent values after completion. Avoid graph splits and retaining all intermediate outputs. Replay isolated operations when instrumentation alters execution.
- Use the [guarded workflow](NPU-PLAN.md#short-device-checks). Require AC, memory monitoring, 20 GiB free reserve, 75 °C stop and one trial at a time. Cap each new probe at 120 seconds. Stop on hardware errors, inspect FastRPC references and never retry automatically. Keep tensor dumps and SDK artifacts private.

## Ordered experiments and exit criteria

| Step | Experiment | Required evidence to close |
|---|---|---|
| 1. Locate the layer | **Complete for the ordinary versus two-forward sequence probe.** Compare the latest committed K, V, convolution history r and delayed value s across 40 layers. | [All 160 comparisons](results/npu/states.csv) matched at committed length 29. All four buffers first differed by layer index at layer 0 at lengths 35 and 39. CPU attribution remains open. |
| 2. Locate the operation | Replay long token 2 from the prompt plus one forced token. For sequence, inspect committed lengths 30–34 between the known checkpoints. Compare embeddings, normalization, projections, convolution, attention, residual and expert branches in graph dependency order. | Identify the earliest reproducible output difference with matching inputs and prior state. If fused, report the fused boundary until a decomposition reproduces it. Substitute the reference output in isolated replay and measure downstream margin changes to test causality. |
| 3. Compare accumulation | Replay that operation on identical inputs. Separate input rounding, partial-sum precision and final output casting. Compare explicit FP16 and FP32 accumulation controls with the same reduction order against a high-precision reference. | Report errors, margin and actual kernel for each supported variant. Verify accumulator precision from implementation or instruction evidence. Mark inaccessible variants unknown. An F16 output alone proves nothing about accumulation. |
| 4. Check quantization and repacking | Decode selected original and packed Q4_K, Q6_K and Q8_0 blocks independently. Cover first and last tiles, expert boundaries, scales, minima, padding and nontrivial strides. Compare products with identical activations. | Lossless packing must preserve every logical code and scale tested. Document any conversion separately. Distinguish dequantization error from reduction error before changing kernel policy. |
| 5. Validate attention | Replay one committed row alone and in a verification batch with identical visible history. Compare Q/K/V, positional transforms used by the graph, mask, scaled scores, softmax and value aggregation. Perturb only future rows. | No future-row influence on the committed result. Record the earliest out-of-tolerance stage and check the same row against CPU. |
| 6. Validate recurrent updates | Start from the same r and s snapshot. Compare two single-token updates with a two-row advance. Test both convolution taps, bias and delayed state with original shapes. | Match each committed transition against CPU within the declared tolerance. Check history ordering and that rejected rows cannot alter the next committed transition. |
| 7. Validate KV storage | Log write indices before execution. Compare all visible cache rows, positions and valid lengths after each commit. Test the 127/128/129-token boundary. | Stored values match the expected cache-format cast of projected values. Untouched valid rows stay identical. Distinguish an incorrect projection from an incorrect write. |
| 8. Validate live rollback | Force each accepted prefix length 0–7 in both TiDAR modes, including correction, full acceptance with bonus, EOS and output limit. Compare with ordinary replay of exactly the committed IDs. | Verify committed IDs, next position, visible KV, r/s, next logits and next greedy ID. Poison rejected slots in a test buffer to detect stale reads. The [standalone prefix test](scripts/npu/verify.cpp) covers only the count. |
| 9. Decide on a kernel | Only if a matched replay implicates arithmetic and existing dispatch cannot fix it, implement a narrowly scoped Hexagon path. Keep original weights, defaults and fallback guards. | Demonstrate improvement on the isolated case and its full-model margin. Profile HTP0 for widths 1, 7, 8, 16 and 24 where applicable. Reject regressions or CPU compute. Skip if a layout, state or dispatch fix suffices. |
| 10. Pass the reference suite | Run the frozen 14 requests separately in ordinary, two-forward and single-forward modes. Compare with the same CPU reference and compare TiDAR with ordinary Hexagon. | Require 14/14 in each mode, 42/42 total, including EOS and stop reason. Confirm drafting actually occurred on eligible requests. Preserve all failures and first differing positions. Never regenerate the reference to pass a change. |
| 11. Expand coverage | Add held-out prompts, near-tied logits, repeated text, structured JSON, short output limits, partial batches, cache resets and consecutive uncached requests. Include a negative test that deliberately corrupts a state index. | Freeze expectations before tuning. Run the small suite twice from clean state. Require repeatable IDs and stops, and detection of the seeded fault. Publish held-out results separately. |

## First deliverable

Produce one short report per failure family with the last matching input, first different output, error metrics, winning and runner-up IDs, and the effect of one controlled intervention. Start with the [existing incremental evidence](NPU-COMPATIBILITY.md#persistent-attention-and-convolution-state). All 40 expert selections already agreed on the disputed sequence row. Revisit routing only if the earlier rows or continuous scores implicate it.

Keep the [engineering checklist](NPU-PROGRESS.md) current. Passing this plan does not independently certify zero CPU model computation. That requires a separate execution audit.
