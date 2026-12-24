# ZAYA 1.5 Diffusion on Snapdragon X2

Can a Snapdragon X2 Elite Extreme finish a coding request faster by drafting and verifying several tokens at once? This independent project compares ordinary decoding with two TiDAR self-speculative modes on a 48 GB ASUS Zenbook A16 running ARM64 Linux.

**Experimental weights** · [Q4_K_M (6.45 GB)](https://huggingface.co/Jpluethe/ZAYA1.5-8B-Diffusion-Snapdragon-X2-GGUF/resolve/main/ZAYA1.5-8B-Diffusion-TiDAR-Q4_K_M.gguf?download=true) · [BF16 reference (19.12 GB)](https://huggingface.co/Jpluethe/ZAYA1.5-8B-Diffusion-Snapdragon-X2-GGUF/resolve/main/ZAYA1.5-8B-Diffusion-TiDAR-BF16.gguf?download=true) · [SHA-256](results/SHA256SUMS) · [Run instructions](REPRODUCE.md#download-one-published-gguf)

[Experimental terminal chat](NPU-FUSED.md#terminal-chat) · [40-layer Hexagon results](NPU-FUSED.md)

Start with Q4_K_M and ordinary CPU decoding. Both TiDAR modes matched their respective baseline on three short chat prompts for each file. On raw Q4_K_M requests, each mode matched 11/14 with the stock server and 14/14 with the [optional CPU workaround](results/consistency.md). The workaround also changed eight ordinary outputs. In the [BF16 raw tests](results/README.md#bf16-raw-completions), both modes matched 13/14. The long prompt diverged at token 20. Both modes matched on a focused retest with the workaround.

## How ZAYA runs on Snapdragon

[![Pip illustrates parallel drafting and left-to-right verification. Custom Hexagon projections raised exact matches from 6 to 12 of 14 requests in each TiDAR mode.](graphics/zaya-on-snapdragon.png)](graphics/zaya-on-snapdragon.png)

[TiDAR means “Think in Diffusion, Talk in Autoregression.”](https://arxiv.org/abs/2511.08923) In this single-forward example, Pip gets three guesses right. ZAYA replaces “a” with “two” and takes its next seven guesses from positions 5 through 11. The chart compares complete Q4_K_M outputs with ordinary greedy CPU decoding. The green tiles count exact matches, regardless of whether the answers were factually correct.

[Full-size infographic (2880 × 1800)](graphics/zaya-on-snapdragon.png) · [Printable PDF](graphics/zaya-on-snapdragon.pdf) · [Editable SVG](graphics/zaya-on-snapdragon.svg) · [Pip, our project mascot](graphics/pip.png) · [Zyphra’s explanation of single-forward decoding](https://www.zyphra.com/our-work/zaya1.5-8b-diffusion)

To rebuild the 16:10 workspace graphic, run `node scripts/workspace.mjs` with librsvg, Adwaita Sans and Liberation Mono installed.

[CPU build and test instructions](REPRODUCE.md) · [Experiment plan](PLAN.md) · [Hugging Face model card](https://huggingface.co/Jpluethe/ZAYA1.5-8B-Diffusion-Snapdragon-X2-GGUF) · [Upstream model](https://huggingface.co/Zyphra/ZAYA1.5-8B-Diffusion)

**[First CPU results](results/README.md) • 23 December 2026** — The ARM64 server runs all three modes. On four lower-frequency cores, ordinary decoding reached 37.1–37.5 tokens/s on three short chat prompts. Both TiDAR modes matched those outputs and ran slower. These rates are for Q4_K_M. The BF16 run used different repacking settings.

## Primary engineering goal — ZAYA on Hexagon v81

[Plan and build](NPU-PLAN.md) · [Correctness plan](NPU-CORRECTNESS.md) · [Checklist](NPU-PROGRESS.md) · [Execution design](NPU-ARCHITECTURE.md) · [Compatibility](NPU-COMPATIBILITY.md) · [Measurements](NPU-BENCHMARKS.md) · [Blockers](NPU-BLOCKERS.md)

### Snapdragon X2 NPU results · 23 December 2026

**Both TiDAR modes matched ordinary CPU decoding on 12 of 14 requests with custom Hexagon projections across 40 layers.** The standard Hexagon runtime matched 6 of 14 in each mode. The experiment changes the runtime and uses the published Q4_K_M file unchanged.

| Decoding mode | Standard Hexagon | Custom Q/K/V projections | Layers with custom projections |
|---|---:|---:|---:|
| Ordinary | 11/14 | 6/14 | First layer only |
| Two-forward TiDAR | 6/14 | 12/14 | First 4 or all 40 |
| Single-forward TiDAR | 6/14 | 12/14 | All 40 |

Each match requires identical output tokens and stopping reason. The two 40-layer candidates recovered five sequence lengths and one repetition request. JSON diverged at token 1 and the long prompt at token 5. Ordinary decoding regressed with all three custom projections in layer zero, so we stopped expanding that configuration. These checks measure agreement on a small suite. They do not establish general answer quality.

The custom HVX kernel rounds activations and multiplies them by the original quantized weights in one operation per projection. It uses 720 KiB of explicit scratch space instead of materializing 24 MiB of intermediate tensors in the earlier diagnostic. Total memory savings remain unmeasured. Separate 40-layer traces confirmed 6,000 timed custom calls in two-forward TiDAR and 4,800 in single-forward TiDAR. **Full NPU-only execution remains unverified.** The host still compares draft tokens.

The extra precision cost time. On one 1,801-token prompt, two-forward TiDAR took 7.90 seconds with the standard runtime, 11.35 seconds with four custom layers and 19.63 seconds with forty. Output histories differed. See the [experiment and setup](NPU-FUSED.md), [latency observations](NPU-BENCHMARKS.md#fused-hvx-projection-checks), [prediction results](results/npu/fused-predictions.json) and [isolated projection errors](results/npu/fused-isolated.json).

Two experimental changes preserved all 14 outputs of their respective Hexagon controls. One selects the highest-scoring expert directly. The other computes both convolution taps together while preserving the original tensor shapes for addition.

A [standalone test](NPU-ARCHITECTURE.md#direct-greedy-verification-fixture) reused one device graph to check how many of seven guesses to keep. It passed all eight possibilities, from rejecting the first guess to accepting all seven. Integrating that check into live generation is still ahead.

The experimental `./run-zaya --npu-only` launcher rejects CPU graph computation and host sampling. The twelve performance cores were faster on the measured chat workload. Those throughput measurements predate the plugin rebuild. The previously failing FastRPC allocation succeeded after reboot, though the original failure remains unexplained.

### Projection-only hybrid

Use `./run-zaya --hexagon` on the prepared A16 for hybrid inference. Hexagon runs the TiDAR draft projection and Oryon verifies the candidates. Both speculative modes matched the ordinary CPU output on three short chat prompts. [Setup, measured operations and limitations](HEXAGON.md)

## Run on the prepared A16

For terminal chat on the prepared Zenbook, run `./run-zaya --chat` in your SSH session. Wait for `You >` and type a message. Use `/new` to clear the conversation and `/quit` to shut down. Keep AC connected and run only one guarded session at a time. This experimental mode uses [four custom projection layers with two-forward TiDAR](NPU-FUSED.md#terminal-chat). It can give incorrect answers, including on simple arithmetic.

From this checkout, run `./run-zaya` and open [the local server](http://127.0.0.1:8080). The launcher uses the sibling HexEngine lab guard, requires AC power and stops after two hours or at the thermal cutoff. Stop it earlier with Ctrl+C. To test speculation, use `./run-zaya draft-tidar` or `./run-zaya draft-tidar-sf` instead. New checkouts need the [runtime build and Q4_K_M download](REPRODUCE.md).

For the optional [consistent CPU build](REPRODUCE.md#compare-q4_k_m-with-consistent-cpu-kernels), use `./run-zaya --consistent` and compare it with `./run-zaya --consistent draft-tidar-sf`. The original launcher defaults are unchanged.

## Check the weights

The [official Q4_K_M](https://huggingface.co/Zyphra/ZAYA1.5-8B-Diffusion-GGUF/tree/6f93f2b4b308c3337f4b2bd29a1c5627e3115c6a) contains 1,163 tensors. Its header lacks `tidar_output.weight`, `markov_w1.weight`, `markov_w2.weight` and `zaya1.block_size`. This file cannot exercise the draft path in the [reviewed llama.cpp implementation](https://github.com/ggml-org/llama.cpp/pull/35031).

Run with Python 3.10+ and its standard library. The first command requests only the first 16 MiB of the pinned file. The second accepts a local GGUF v3 file.

```sh
python3 scripts/check_heads.py
python3 scripts/check_heads.py models/ZAYA1.5-8B-Diffusion-TiDAR-Q4_K_M.gguf
```

The first command should exit 1 for the inspected revision. Exit 0 means the expected names, architecture, block size and head dimensions passed. Numerical correctness and actual drafting still require runtime tests. The checker stops if the header exceeds 16 MiB.

## Next steps

1. Compare JSON logits at the first token and long-prompt logits through token 5. Check routing and recurrent state on identical histories before changing the kernel.
2. Connect on-device draft verification to live sampling and test rollback and end-of-sequence handling.
3. Audit remaining CPU computation and compare performance again once output agreement improves.

## Acknowledgments

Thank you to everyone whose work made this Snapdragon experiment possible.

- [Zyphra](https://huggingface.co/Zyphra/ZAYA1.5-8B-Diffusion) for releasing ZAYA and the original weights, including the draft tensors we recovered for these GGUFs.
- NVIDIA Research and the authors of [TiDAR](https://arxiv.org/abs/2511.08923) for showing how one model can draft in parallel and verify tokens from left to right.
- [@varun10221](https://github.com/varun10221) for implementing [TiDAR decoding for ZAYA in llama.cpp](https://github.com/ggml-org/llama.cpp/pull/35031).
- The [llama.cpp](https://github.com/ggml-org/llama.cpp) and [ggml](https://github.com/ggml-org/ggml) contributors for the inference runtime and tensor operations we built on.
- Qualcomm and the Hexagon development community for the tools and software that made it possible to write and profile custom NPU kernels.
- The ARM64 Linux and wider open-source communities for the drivers, build tools and shared knowledge that helped get this running on the Zenbook.

I used OpenAI Codex to help build the experimental ARM64 runtime, develop the HVX kernel and compare the results against CPU decoding.

## License

The [MIT license](LICENSE) covers original project code and documentation. Zyphra distributes the [source weights](https://huggingface.co/Zyphra/ZAYA1.5-8B-Diffusion) under Apache 2.0. Third-party software and weights retain their own terms.
