---
base_model: Zyphra/ZAYA1.5-8B-Diffusion
license: apache-2.0
tags:
- gguf
- snapdragon
- speculative-decoding
---

# ZAYA 1.5 Diffusion for Snapdragon X2

**Pre-release • No weights are available here yet.** This independent research project has tested a local GGUF conversion for ARM64 Linux on the ASUS Zenbook A16 with Snapdragon X2 Elite Extreme and 48 GB of shared memory.

## How ZAYA runs on Snapdragon

[![Pip shows how ZAYA checks seven guesses while preparing the next draft on Snapdragon X2.](https://huggingface.co/Jpluethe/ZAYA1.5-8B-Diffusion-Snapdragon-X2-GGUF/resolve/main/graphics/zaya-on-snapdragon.png)](https://huggingface.co/Jpluethe/ZAYA1.5-8B-Diffusion-Snapdragon-X2-GGUF/resolve/main/graphics/zaya-on-snapdragon.png)

Pip’s story takes a turn at “a”. ZAYA keeps three guesses, adds “two” as the fourth token, then uses positions 5 through 11 for the next seven guesses.

[Full-size infographic (2880 × 1800)](https://huggingface.co/Jpluethe/ZAYA1.5-8B-Diffusion-Snapdragon-X2-GGUF/resolve/main/graphics/zaya-on-snapdragon.png) · [Printable PDF](https://huggingface.co/Jpluethe/ZAYA1.5-8B-Diffusion-Snapdragon-X2-GGUF/resolve/main/graphics/zaya-on-snapdragon.pdf) · [Editable SVG](https://huggingface.co/Jpluethe/ZAYA1.5-8B-Diffusion-Snapdragon-X2-GGUF/resolve/main/graphics/zaya-on-snapdragon.svg?download=true) · [Pip, our project mascot](https://huggingface.co/Jpluethe/ZAYA1.5-8B-Diffusion-Snapdragon-X2-GGUF/resolve/main/graphics/pip.png)

[Zyphra’s architecture notes](https://www.zyphra.com/our-work/zaya1.5-8b-diffusion) explain how the model checks the current draft and prepares 16 blank positions in the same pass.

## What we tested

The 6.45 GB Q4_K_M conversion preserves all three draft tensors and a block size of 16. The draft projection uses Q8_0 and both Markov matrices use F16. We tested ordinary decoding and both TiDAR modes from [llama.cpp PR #35031](https://github.com/ggml-org/llama.cpp/pull/35031).

Both TiDAR modes accepted drafts and matched ordinary greedy decoding on three short chat prompts. They ran slower on four threads. Both differed from ordinary decoding on the same three of 14 raw completion requests. We’re keeping the weights local while we investigate those differences.

Next we’ll replay the first mismatched tokens and compare scores in BF16 and Q4_K_M. The [GitHub project](https://github.com/JLuethe/snapdragon-x2-zaya-diffusion) includes [per-request results](https://github.com/JLuethe/snapdragon-x2-zaya-diffusion/tree/main/results), [build instructions](https://github.com/JLuethe/snapdragon-x2-zaya-diffusion/blob/main/REPRODUCE.md) and [file checksums](https://github.com/JLuethe/snapdragon-x2-zaya-diffusion/blob/main/results/SHA256SUMS).

## Source and license

The conversion uses [Zyphra’s original checkpoint](https://huggingface.co/Zyphra/ZAYA1.5-8B-Diffusion/tree/78515d407392a24f39c3791254ec3e149de85153) under Apache 2.0. See the [original model card](https://huggingface.co/Zyphra/ZAYA1.5-8B-Diffusion) for training, evaluation and intended use.
