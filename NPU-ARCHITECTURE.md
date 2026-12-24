# ZAYA execution on Hexagon v81

The engineering objective is all neural computation on HTP0. Oryon owns the API, tokenizer, request scheduling, positions, masks, sequence management and control flow. The current experiment uses the original Q4_K_M TiDAR GGUF, the pinned llama.cpp TiDAR branch and a process-local ggml backend. The [CPU](REPRODUCE.md) and [projection-only](HEXAGON.md) launchers retain their existing libraries.

## Execution path

1. FastRPC uses the MSM PRIME library from the Dory and Nemotron Decision work. The ARM64 plugin submits DSP queue batches to the v81 library. HTP0 is the only permitted compute backend in strict mode.
2. Place all 40 blocks and output on HTP0. Explicitly move the tied embedding, input scale, TiDAR projection and Markov tables too. Disable opportunistic op offload, host buffers and automatic fitting. Use one sequence, context 4096, physical microbatch 128, seven draft tokens and no context checkpoints.
3. For each block, normalize and project Q, K and V. Compressed convolutional attention uses grouped convolution, recurrent state, head normalization, RoPE and cached attention. Materialize the permuted convolution before the broadcast bias when its strides require it. This removes a CPU ADD. The CCA state survives decode steps.
4. The router combines its input with the previous routing state, uses two GELU transforms, normalization and softmax, then compares the best of 16 expert scores against a skip score. The selected expert runs gate/up, SwiGLU and down projections. Skip, weighting, residuals and scaling stay in the graph.
5. For TiDAR, rollback needs slots K−1 down to zero. The isolated graph computes K minus the inclusive cumulative sum of K ones. An out-of-place FILL takes its shape from a view of the convolution tensor. With K = 8 this is exact in float32. The patched unit is specific to this model and bounds K at 32. No checkpoint parameters change.
6. Ordinary decode projects with the tied vocabulary weights. Two-forward TiDAR uses a separate canvas pass. Single-forward appends the canvas to verification. The draft graph consumes selected hidden rows, projects through Q8_0 TiDAR weights and applies both Markov tables. Greedy selection runs through a device sampler. The host still compares proposed and selected token IDs, commits the accepted prefix, rolls back state and schedules the next graph.

The single-forward log reported 6649.83 MiB for HTP0 weights, 160 MiB KV, 6.56 MiB recurrent state, about 22 MiB compute scratch and 16.01 MiB device hidden state. These are buffer allocations. Physical traffic, DRAM residency, mapping churn and peak system memory need separate measurements.

## Kernel policy

The default W8A8 path showed large errors. MM_SELECT=2 asks the backend to try FP16 HMX and then HVX. Existing tiled kernels, fused norm/multiply, multiple projections, cache updates and the cached draft graph are reused. The runtime can still propose CPU work. The strict scheduler rejects that plan.

The optional [expert policy](scripts/npu/experts.py) checks the pinned top-1 shapes, tiled Q4_K or Q6_K weights, width 2048, 16 experts and 2–24 rows. It tries the existing HVX solver before HMX and restores the original solver inputs if the tile does not fit VTCM. It leaves other shapes alone. This is custom host dispatch using the upstream vector kernels. No new DSP instructions or SDK binaries ship here.

## Enforcement boundary

The instrumented library checks active non-view nodes before submitting any split and again at direct asynchronous dispatch. A CPU compute node fails the graph. The common sampler exits with code 78 if device selection is absent. The launcher checks the loaded library paths and guard markers, fixes HTP0 settings and keeps the server on loopback. Use greedy requests without grammar, tools or probability outputs. An unsupported request can stop this experimental server. Only the measured greedy paths are covered.

The guard cannot see independent arithmetic outside ggml or prove what a plugin did internally. Host synchronization, candidate bookkeeping, control decisions and transfers remain. Each new graph family needs scheduler and hardware evidence before its coverage is accepted.

## Single-token convolution prototype

The ordinary probe reported 640 HVX flat F32 × F16 matrix products in 47.57 ms. These correspond to two grouped convolution taps per layer over eight incremental steps. The [optional CCA unit](scripts/npu/cca.inc) views the two adjacent input columns and weight banks as 20 independent groups of width 128. One batched multiply produces two sets of ten results. The original order of addition and bias is preserved. No weights are rewritten. Only contiguous single-sequence single-step inputs take this path. The flat output changed raw token 11. The experimental --cca-shaped path preserves the three-dimensional tap views and restores the original bias shape. This retained F16 multiply output and agreed with standard AR on all 14 raw requests. Both remain outside the public launcher.

## Direct greedy verification fixture

[verify.cpp](scripts/npu/verify.cpp) uses a single HTP0 backend, one graph and one 2,701,696-byte tensor buffer across eight submissions. Each submission includes a 16-way router with negative scores and ties, a synthetic 512-token projection and the pinned seven-step TiDAR Markov chain. The uncorrected logits favor IDs 19–25. Each preceding corrected ID contributes a bias to the next winner, producing IDs 3–9. The harness checks every ID. One submission can contain multiple kernels. HTP0 reported seven fused multiply-add events per submission.

For greedy verification, cast both integer ID vectors to F32, subtract, square and take a cumulative sum. The positive entries count the rejected suffix, including later matches. Subtract that count from seven. A second branch checks the adjacent IDs 236743 and 236744 at each possible rejection position. The launcher disables precision lowering for this isolated graph. Full-model integration needs the same ID precision without changing the rest of the model's arithmetic.

The fixture reads IDs back for validation. Live server acceptance, bonus-token handling, EOS, checkpoint rollback and recurrent-state updates still need integration. The buffer size excludes backend workspace and driver allocations.
