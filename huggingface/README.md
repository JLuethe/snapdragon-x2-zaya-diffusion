---
base_model: Zyphra/ZAYA1.5-8B-Diffusion
license: apache-2.0
tags:
- gguf
- snapdragon
- speculative-decoding
---

# ZAYA 1.5 Diffusion for Snapdragon X2

**Experimental release • Q4_K_M and BF16** This independent research project has tested a local GGUF conversion for ARM64 Linux on the ASUS Zenbook A16 with Snapdragon X2 Elite Extreme and 48 GB of shared memory.

## Download and run

[Q4_K_M · 6.45 GB](https://huggingface.co/Jpluethe/ZAYA1.5-8B-Diffusion-Snapdragon-X2-GGUF/resolve/main/ZAYA1.5-8B-Diffusion-TiDAR-Q4_K_M.gguf?download=true) · [BF16 reference · 19.12 GB](https://huggingface.co/Jpluethe/ZAYA1.5-8B-Diffusion-Snapdragon-X2-GGUF/resolve/main/ZAYA1.5-8B-Diffusion-TiDAR-BF16.gguf?download=true) · [SHA-256 checksums](https://huggingface.co/Jpluethe/ZAYA1.5-8B-Diffusion-Snapdragon-X2-GGUF/blob/main/SHA256SUMS) · [Apache 2.0 license](https://huggingface.co/Jpluethe/ZAYA1.5-8B-Diffusion-Snapdragon-X2-GGUF/blob/main/LICENSE)

This is an independent conversion of Zyphra’s checkpoint. Jpluethe converted the source safetensors to GGUF, trimmed padded vocabulary rows, transposed the second Markov matrix and quantized the Q4_K_M file while keeping higher precision for the draft heads. No additional training was performed.

Use the [pinned llama.cpp build](https://github.com/JLuethe/snapdragon-x2-zaya-diffusion/blob/main/REPRODUCE.md) at commit `2aefca1ff323eda6bf667344c5b63e90704ae706` for TiDAR. Run from the project root with the Hugging Face CLI installed.

```sh
repo=Jpluethe/ZAYA1.5-8B-Diffusion-Snapdragon-X2-GGUF
model=ZAYA1.5-8B-Diffusion-TiDAR-Q4_K_M.gguf
hf download "$repo" "$model" SHA256SUMS --local-dir models
(cd models && grep -F "  $model" SHA256SUMS | sha256sum -c -)
build/bin/llama-server -m "models/$model" -ngl 0 -t 4 -tb 4 -np 1 -c 4096 --host 127.0.0.1 --spec-type none
```

For the BF16 reference, set `model=ZAYA1.5-8B-Diffusion-TiDAR-BF16.gguf` before downloading and add `--no-repack` to the server command. The reference is a GGUF conversion with BF16 and F32 tensors.

To test two-forward or single-forward decoding, replace `--spec-type none` with `--spec-type draft-tidar --spec-draft-n-max 7` or `--spec-type draft-tidar-sf --spec-draft-n-max 7`. Select one file per run. Leave room for context, runtime buffers and the operating system in addition to the file size.

## How ZAYA runs on Snapdragon

[![Pip shows how ZAYA checks seven guesses while preparing the next draft on Snapdragon X2.](https://huggingface.co/Jpluethe/ZAYA1.5-8B-Diffusion-Snapdragon-X2-GGUF/resolve/main/graphics/zaya-on-snapdragon.png)](https://huggingface.co/Jpluethe/ZAYA1.5-8B-Diffusion-Snapdragon-X2-GGUF/resolve/main/graphics/zaya-on-snapdragon.png)

[TiDAR means “Think in Diffusion, Talk in Autoregression.”](https://arxiv.org/abs/2511.08923) In this single-forward example, Pip gets three guesses right. ZAYA replaces “a” with “two” and takes its next seven guesses from positions 5 through 11. The chart compares complete Q4_K_M outputs with ordinary greedy CPU decoding. The green tiles count exact matches, regardless of whether the answers were factually correct.

[Full-size infographic (2880 × 1800)](https://huggingface.co/Jpluethe/ZAYA1.5-8B-Diffusion-Snapdragon-X2-GGUF/resolve/main/graphics/zaya-on-snapdragon.png) · [Printable PDF](https://huggingface.co/Jpluethe/ZAYA1.5-8B-Diffusion-Snapdragon-X2-GGUF/resolve/main/graphics/zaya-on-snapdragon.pdf) · [Editable SVG](https://huggingface.co/Jpluethe/ZAYA1.5-8B-Diffusion-Snapdragon-X2-GGUF/resolve/main/graphics/zaya-on-snapdragon.svg?download=true) · [Pip, our project mascot](https://huggingface.co/Jpluethe/ZAYA1.5-8B-Diffusion-Snapdragon-X2-GGUF/resolve/main/graphics/pip.png)

[Zyphra’s architecture notes](https://www.zyphra.com/our-work/zaya1.5-8b-diffusion) explain how the model checks the current draft and prepares 16 blank positions in the same pass.

## CPU validation

The 6.45 GB Q4_K_M conversion preserves all three draft tensors and a block size of 16. The draft projection uses Q8_0 and both Markov matrices use F16. We tested ordinary decoding and both TiDAR modes from [llama.cpp PR #35031](https://github.com/ggml-org/llama.cpp/pull/35031).

On Q4_K_M, both TiDAR modes accepted drafts and matched ordinary greedy decoding on three short chat prompts. They ran slower on four threads. Both differed from ordinary decoding on the same three of 14 raw completion requests. With an optional CPU backend, both modes matched all 14 requests against that backend’s ordinary baseline. Eight ordinary outputs changed compared with the stock server. Use ordinary decoding for the baseline. Treat speculative decoding as experimental.

On BF16, both TiDAR modes accepted drafts and matched the BF16 baseline on the same three chat prompts with repacking disabled. We verified all 671,096,320 retained BF16 draft-head values against the source tensors. With repacking disabled, both BF16 modes matched 13 of 14 raw completions. Both diverged at output token 20 on the long prompt. On a retest of that prompt alone, the optional backend preserved all 48 ordinary tokens and both modes matched them. The chat checks compare modes within each file. They do not establish equivalence between quantizations or answer quality.

## Snapdragon X2 NPU results · 23 December 2026

**Both TiDAR modes matched ordinary CPU decoding on 12 of 14 requests with custom Hexagon projections across 40 layers.** The standard Hexagon runtime matched 6 of 14 in each mode. The experiment changes the runtime and uses the published Q4_K_M file unchanged.

| Decoding mode | Standard Hexagon | Custom Q/K/V projections | Layers with custom projections |
|---|---:|---:|---:|
| Ordinary | 11/14 | 6/14 | First layer only |
| Two-forward TiDAR | 6/14 | 12/14 | First 4 or all 40 |
| Single-forward TiDAR | 6/14 | 12/14 | All 40 |

Each match requires identical output tokens and stopping reason. The two 40-layer candidates recovered five sequence lengths and one repetition request. JSON diverged at token 1 and the long prompt at token 5. Ordinary decoding regressed with all three custom projections in layer zero, so we stopped expanding that configuration. These checks measure agreement on a small suite. They do not establish general answer quality.

The custom HVX kernel rounds activations and multiplies them by the original quantized weights in one operation per projection. It uses 720 KiB of explicit scratch space instead of materializing 24 MiB of intermediate tensors in the earlier diagnostic. Total memory savings remain unmeasured. Separate 40-layer traces confirmed 6,000 timed custom calls in two-forward TiDAR and 4,800 in single-forward TiDAR. **Full NPU-only execution remains unverified.** The host still compares draft tokens.

The extra precision cost time. On one 1,801-token prompt, two-forward TiDAR took 7.90 seconds with the standard runtime, 11.35 seconds with four custom layers and 19.63 seconds with forty. Output histories differed. See the [experiment and setup](https://github.com/JLuethe/snapdragon-x2-zaya-diffusion/blob/main/NPU-FUSED.md), [latency observations](https://github.com/JLuethe/snapdragon-x2-zaya-diffusion/blob/main/NPU-BENCHMARKS.md#fused-hvx-projection-checks), [prediction results](https://huggingface.co/Jpluethe/ZAYA1.5-8B-Diffusion-Snapdragon-X2-GGUF/blob/main/results/npu/fused-predictions.json) and [isolated projection errors](https://huggingface.co/Jpluethe/ZAYA1.5-8B-Diffusion-Snapdragon-X2-GGUF/blob/main/results/npu/fused-isolated.json).

**Terminal chat on a prepared Zenbook** uses the four-layer two-forward path. In the GitHub checkout, follow the [paired runtime setup](https://github.com/JLuethe/snapdragon-x2-zaya-diffusion/blob/main/NPU-FUSED.md#terminal-chat) and run `./run-zaya --chat` over SSH. Type `/new` to clear history or `/quit` to stop. The GGUF download alone does not install this runtime. The experimental chat can give incorrect answers even on simple arithmetic.

Two experimental changes preserved all 14 outputs of their respective Hexagon controls. One selects the highest-scoring expert directly. The other computes both convolution taps together while preserving the original tensor shapes for addition.

A [standalone test](https://github.com/JLuethe/snapdragon-x2-zaya-diffusion/blob/main/NPU-ARCHITECTURE.md#direct-greedy-verification-fixture) reused one device graph to check how many of seven guesses to keep. It passed all eight possibilities, from rejecting the first guess to accepting all seven. Integrating that check into live generation is still ahead.

For a first run, use ordinary Q4_K_M decoding on CPU. The NPU experiments require the [custom runtime and setup](https://github.com/JLuethe/snapdragon-x2-zaya-diffusion/blob/main/NPU-PLAN.md). The published GGUF files are unchanged.

The [GitHub project](https://github.com/JLuethe/snapdragon-x2-zaya-diffusion) includes [per-request results](https://github.com/JLuethe/snapdragon-x2-zaya-diffusion/tree/main/results), [build instructions](https://github.com/JLuethe/snapdragon-x2-zaya-diffusion/blob/main/REPRODUCE.md) and [file checksums](https://github.com/JLuethe/snapdragon-x2-zaya-diffusion/blob/main/results/SHA256SUMS).

## Acknowledgments

Thank you to everyone whose work made this Snapdragon experiment possible.

- [Zyphra](https://huggingface.co/Zyphra/ZAYA1.5-8B-Diffusion) for releasing ZAYA and the original weights, including the draft tensors we recovered for these GGUFs.
- NVIDIA Research and the authors of [TiDAR](https://arxiv.org/abs/2511.08923) for showing how one model can draft in parallel and verify tokens from left to right.
- [@varun10221](https://github.com/varun10221) for implementing [TiDAR decoding for ZAYA in llama.cpp](https://github.com/ggml-org/llama.cpp/pull/35031).
- The [llama.cpp](https://github.com/ggml-org/llama.cpp) and [ggml](https://github.com/ggml-org/ggml) contributors for the inference runtime and tensor operations we built on.
- Qualcomm and the Hexagon development community for the tools and software that made it possible to write and profile custom NPU kernels.
- The ARM64 Linux and wider open-source communities for the drivers, build tools and shared knowledge that helped get this running on the Zenbook.

I used OpenAI Codex to help build the experimental ARM64 runtime, develop the HVX kernel and compare the results against CPU decoding.

## Source and license

The conversion uses [Zyphra’s original checkpoint](https://huggingface.co/Zyphra/ZAYA1.5-8B-Diffusion/tree/78515d407392a24f39c3791254ec3e149de85153) under Apache 2.0. See the [original model card](https://huggingface.co/Zyphra/ZAYA1.5-8B-Diffusion) for training, evaluation and intended use.

The [MIT license](https://github.com/JLuethe/snapdragon-x2-zaya-diffusion/blob/main/LICENSE) covers the original project code and documentation on GitHub. The GGUF weights here retain the [Apache 2.0 license](https://huggingface.co/Jpluethe/ZAYA1.5-8B-Diffusion-Snapdragon-X2-GGUF/blob/main/LICENSE).
