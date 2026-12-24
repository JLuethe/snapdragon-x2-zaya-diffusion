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

The goal is to preserve the diffusion output layer and Markov head so the same checkpoint can be used for ordinary decoding and both TiDAR decoding modes in [llama.cpp PR #35031](https://github.com/ggml-org/llama.cpp/pull/35031).

The [project repository](https://github.com/JLuethe/snapdragon-x2-zaya-diffusion) contains the header check and experiment plan. [Initial A16 measurements](https://github.com/JLuethe/snapdragon-x2-zaya-diffusion/tree/main/results) show that both TiDAR modes accepted drafts and agreed with ordinary greedy decoding on three short chat prompts. They ran slower on four CPU threads. Both differed from ordinary decoding on three of 14 raw completion requests. The local 6.45 GB conversion remains under investigation.

## Release criteria

- Verify the draft tensors and block size after conversion and quantization.
- Confirm active drafting on the laptop and compare greedy outputs against ordinary decoding.
- Document the runtime revision, quantization settings, file hashes, launch commands and measured limitations.

## Source and license

The planned conversion uses [Zyphra's original checkpoint](https://huggingface.co/Zyphra/ZAYA1.5-8B-Diffusion/tree/78515d407392a24f39c3791254ec3e149de85153) under Apache 2.0. See the [original model card](https://huggingface.co/Zyphra/ZAYA1.5-8B-Diffusion) for training, evaluation and intended use.
