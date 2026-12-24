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

Gap is the first minus second log probability. On the sequence boundary CPU and device reverse the same two candidates. Ordinary incremental device decoding chose 3729. Both TiDAR paths and batched device replay chose 236743. This narrows the investigation to shape and state sensitivity. Disabling internal F32-to-F16 lowering alone did not restore the CPU choice. The CPU long replay itself changed from incremental ID 234568 to 69144. Standard ordinary first diverged on that input at token 2, earlier than this probe. A direct capture of the incremental token-2 state is still needed.
