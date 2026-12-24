# Graph compatibility and numerical audit

[Operation-by-operation CSV](results/npu/compatibility.csv) · [DSP kernels by type](results/npu/kernels.csv) · [Per-layer weight events](results/npu/layers.csv) · [Counts and tokens](results/npu/profiles.json)

The matrix covers observed graphs for this Q4_K_M build. Columns count scheduled nodes across a request. The ordinary two-token initialization graph is excluded. TiDAR starts with the real eight-token prompt. Metadata and inactive nodes are separated. Views, permutes, reshapes and transposes alone perform no model arithmetic. DSP fusion and lowering change operation names and counts. A timed kernel can represent several graph nodes.

| Run | CPU compute nodes | HTP0 compute nodes | Timed blocks with Q/K/V/O and both expert weights |
|---|---:|---:|---:|
| One block, original | 6541 | 193 | 1 |
| One block, contiguous CCA and FP16 policy | 6579 | 195 | 1 |
| Four blocks | 6072 | 702 | 4 |
| Ten blocks | 5058 | 1716 | 10 |
| Twenty blocks | 3368 | 3406 | 20 |
| Forty blocks, host embedding and head | 4 | 6770 | 40 |
| Strict ordinary | 0 | 30388 | 40 |
| Strict two-forward | 0 | 35295 | 40 |
| Strict single-forward | 0 | 23634 | 40 |

The ladder generated two tokens. The three strict probes generated nine each and matched the CPU IDs. The five [input widths](results/npu/widths.json) are one-block tests. A width of one here means one input token. None of these tests establishes exhaustive coverage for other contexts or quantizations.

## CPU work observed

- CPU baseline executes the model on Oryon. The original hybrid moves only the TiDAR projection. Partial block trials retain the earlier blocks, embedding and final projection on CPU. See each CPU row in the matrix for exact totals.
- The original one-block test additionally placed the strided convolution bias ADD on CPU. Pure HVX selection left two MUL_MAT_ID operations and SWIGLU there per forward. At forty blocks the remaining two operations per forward were GET_ROWS and the tied output MUL_MAT.
- Before the slot rewrite, 80 ARANGE operations per transformer graph remained on CPU. Two-forward accumulated 1280 and single-forward 720. Each emitted nine copies of token 38. Both the CPU and device slot rewrite passed the short control. The precise failure mechanism at that boundary remains open.
- Strict traces show device embedding, output projection, expert matrices, attention, greedy ARGMAX and both TiDAR heads where used. No active CPU graph node appeared. Host token ID comparison, sequence rollback orchestration and sampling bookkeeping remain. An unrestricted zero-fallback claim requires an independent host audit.

## Where the outputs went wrong

An eight-token prefix and the following decode step were replayed at the final block. The CPU and candidate input at l_out-38 matched exactly. The first nonzero difference was RMS_NORM with maximum absolute error 0.000003815. Default Q and K relative L2 errors were 0.00812 and 0.00694. The Q6_K value projection was the first large discrepancy. Removing the layout fallback alone still gave IDs 10834 and 2536 instead of 108 and 11634.

| Arithmetic policy | V relative L2 | Attention output | Block output | Logits |
|---|---:|---:|---:|---:|
| [Default W8A8](results/npu/auto.csv) | .37834 | 2.23590 | .99392 | .49090 |
| [Disable FWHT](results/npu/nofwht.csv) | .00784 | 3.07121 | 1.83725 | .59694 |
| [HVX preference](results/npu/hvx.csv) | .00427 | .00826 | .00623 | .00225 |
| [FP16 HMX with HVX](results/npu/fp16.csv) | .00391 | .00703 | .01270 | .00478 |

The table uses prefill. FP16-policy decode block and logit errors were .02012 and .01584. The final projection in this isolation experiment was on CPU. Matching tokens allow further tests, while nonzero errors still matter. The captures compare operation, name, type, shape and occurrence, using each tensor's own strides. They record alignment modulo 128 and finite checks. Only written KV rows are scored. Each file contains 202 matched rows including context around the layer. Capture breaks fusion, so timing and ordinary graph placement come from separate runs.

## Fixed-history replay

[Top five log probabilities](results/npu/margins.json) were collected with diagnostic host probability readout. This deliberately disables device sampling. Each request tokenizes the original prompt and appends the fresh CPU tokens before a selected position. The complete history is evaluated as a new prompt. This controls token history but changes batching and cache construction. It does not recreate the original verification graph.

| Boundary | CPU top ID / gap | Standard device | Expert policy | Disable F32 lowering |
|---|---:|---:|---:|---:|
| Sequence 11 | 3729 / .0811 | 236743 / .0967 | 236743 / .0967 | 236743 / .1177 |
| JSON 4 | 182880 / .6429 | 239219 / .3121 | 239219 / .3121 | 239219 / .3616 |
| Prose 1 | 136189 / .1745 | 136189 / .0499 | 70525 / .0267 | 136189 / .0247 |
| Repetition 6 | 35651 / .4593 | 36116 / .7260 | 36116 / .7260 | 36116 / .7637 |
| Long 5 | 69144 / .0024 | 69144 / .1047 | 95830 / .0216 | 69144 / .0731 |

Gap is the first minus second log probability. On the sequence boundary CPU and device reverse the same two candidates. Ordinary incremental device decoding chose 3729. Both TiDAR paths and batched device replay chose 236743. This narrows the investigation to shape and state sensitivity. Disabling internal F32-to-F16 lowering alone did not restore the CPU choice. The CPU long replay itself changed from incremental ID 234568 to 69144. Standard ordinary first diverged on that input at token 2, earlier than this probe. The [later token-2 capture](NPU-CORRECTNESS-RESULTS.md) reproduced the split on matched input IDs.

## Incremental and speculative scores

[Measured rankings](results/npu/incremental.json) come from the actual generation request, including accepted draft rows. We retained the original temperature, context, prompts and generation limits. Diagnostic requests collect the top five pre-sampling log probabilities on the host. They exercise the strict graph guard on device runs, with host probability readout and host sampling. All 20 control completions across four configurations matched the prior IDs and stops. Each row below has the same generated prefix up to the measured token.

| Prompt and token | Four-core CPU | HTP ordinary | HTP two-forward | HTP single-forward |
|---|---:|---:|---:|---:|
| Sequence 11 | 3729 / .1380 | 3729 / .0346 | 236743 / .0938 | 236743 / .0938 |
| JSON 4 | 182880 / .5273 | 239219 / .4150 | 239219 / .2812 | 239219 / .2812 |
| Prose 1 | 136189 / .1745 | 136189 / .0499 | 136189 / .0168 | 136189 / .0168 |
| Repetition 6 | 35651 / .5664 | 36116 / .3742 | 36116 / .7578 | 36116 / .7578 |
| Long 2 | 237051 / .5396 | 15142 / .0269 | 237051 / .0586 | 237051 / .0914 |

Values are the winning token ID and gap to the runner-up. On sequence 11 both speculative modes reverse the ordinary ranking of 3729 and 236743. On long 2 both agree with the CPU while ordinary decoding reverses 237051 and 15142. JSON and repetition already differ on ordinary decoding. A speculative acceptance change alone cannot account for all these results.

## Dispatch and draft-size controls

The [small-batch policy](scripts/npu/vector.py) makes tiled Q4_K and Q6_K multiplies with up to 24 rows ineligible for HMX. The [eight-token probe](results/npu/vector-dispatch.json) recorded the vocabulary projection switching from HMX to HVX at widths 5, 7 and 8. Both probes matched the nine CPU IDs. However, the five-prompt diagnostic still showed the sequence reversal and the long prompt diverged at the first token in all three modes. The long token-2 scores therefore have different histories. The policy also affects short final chunks of long prompts. It stays experimental.

The [isolated vocabulary test](results/npu/vocab-dispatch.json) used the original 29-token raw sequence prompt, device sampling and a 15-token limit. Restricting the change to the tied 2048 × 262147 Q6_K output matrix moved both eight-row calls to HVX. All 15 IDs stayed identical to the standard two-forward control. Lowering the maximum draft from seven to three under the standard solver produced the same 15 IDs in both modes. All four traces had timed evidence for 40 blocks, 15 backend samples and zero active CPU graph nodes.

Neither the output projection switch nor the shorter draft fixed token 11. The next comparison should hold the history and attention mask fixed and capture layer outputs and expert IDs for the accepted row before vocabulary projection. Check where ordinary and verification paths first disagree on the selected expert or skip decision.

## Routing at sequence token 11

The [accepted-prefix routing comparison](results/npu/routes.csv) found identical top-1 expert IDs in all 40 layers. Neither path skipped an expert on this row. This rules out a changed discrete routing decision for this prediction in the captured graphs. Expert scores, preceding rows, attention and recurrent state can still differ.

The comparison aligns ordinary graph 12, row 0 with two-forward graph 7, row 3. After the initial token the first verification committed six tokens, including five accepted drafts. The second accepted three drafts and emitted the correction at position 11. Both runs reproduced their uninstrumented output IDs and stops. The ordinary vocabulary score difference was .03464, consistent with the separate probability readout. The eight-row verification output exceeds the 8 MiB dump limit by 96 bytes. Its ranking comes from the independent incremental diagnostic.

Splitting the graph at intermediate operations changed generated IDs. Retaining every block output also changed ordinary token 11. Both captures were rejected. The final experiment retained only routing tensors and final logits through normal split completion. It does not establish equality of the hidden states.

## Persistent attention and convolution state

The [standard state probe](results/npu/states.csv) compares the latest committed K and V rows and the corresponding convolution history (r) and delayed value (s) at each layer. The 29-token raw prompt, the first verification and the second verification give committed lengths 29, 35 and 39. For two-forward these use rollback slots 0, 2 and 4. The reducer checks the actual KV write indices captured before graph execution. It reads persistent storage after completion, preserving normal graph fusion. Earlier post-execution index captures were discarded because scratch space had been reused.

All 160 comparisons at length 29 matched exactly. At 35 and 39 all four buffers differed starting at layer zero. At 39 the relative L2 errors for K, V, r and s at layer zero were 0.000872, 0.004781, 0.001248 and 0.009526. These are comparisons between ordinary and two-forward Hexagon paths. They do not establish which values are closer to CPU.

A [Q/K/V-only HVX experiment](results/npu/states-qkv.csv) changed the short input projections while leaving the 29-token prefill eligible for HMX. At length 39 the layer-zero errors fell to 0.000557, 0.002746, 0.000675 and 0.005159. Final-layer V error rose from 0.009487 to 0.010394. Both experiments reproduced the original token-11 disagreement and the same draft acceptance. This isolates sensitivity to projection dispatch without establishing a rollback bug or a fix.

## Short graph validation

The paired CCA prototype with one-dimensional views produced F32 output for the batched product and changed raw sequence token 11 from 3729 to 236743. Keeping the tap views at 128 × 1 × 10 restored F16 product output and the original sequence through EOS. The two changes covary, so the experiment cannot isolate rounding as the sole cause. JSON, repeat and long still differ from CPU. Direct expert ARGMAX retained all eight two-forward disagreements. See the [comparison table](NPU-BENCHMARKS.md#short-functional-checks).

The [standalone fixture](NPU-ARCHITECTURE.md#direct-greedy-verification-fixture) passed all eight prefix lengths. The diagnostic checks the exact positive-cycle event counts for the pinned build and rejects incomplete profiles.
