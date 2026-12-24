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

Pip’s story takes a turn at “a”. ZAYA keeps three guesses, adds “two” as the fourth token, then uses positions 5 through 11 for the next seven guesses.

[Full-size infographic (2880 × 1800)](https://huggingface.co/Jpluethe/ZAYA1.5-8B-Diffusion-Snapdragon-X2-GGUF/resolve/main/graphics/zaya-on-snapdragon.png) · [Printable PDF](https://huggingface.co/Jpluethe/ZAYA1.5-8B-Diffusion-Snapdragon-X2-GGUF/resolve/main/graphics/zaya-on-snapdragon.pdf) · [Editable SVG](https://huggingface.co/Jpluethe/ZAYA1.5-8B-Diffusion-Snapdragon-X2-GGUF/resolve/main/graphics/zaya-on-snapdragon.svg?download=true) · [Pip, our project mascot](https://huggingface.co/Jpluethe/ZAYA1.5-8B-Diffusion-Snapdragon-X2-GGUF/resolve/main/graphics/pip.png)

[Zyphra’s architecture notes](https://www.zyphra.com/our-work/zaya1.5-8b-diffusion) explain how the model checks the current draft and prepares 16 blank positions in the same pass.

## What we tested

The 6.45 GB Q4_K_M conversion preserves all three draft tensors and a block size of 16. The draft projection uses Q8_0 and both Markov matrices use F16. We tested ordinary decoding and both TiDAR modes from [llama.cpp PR #35031](https://github.com/ggml-org/llama.cpp/pull/35031).

On Q4_K_M, both TiDAR modes accepted drafts and matched ordinary greedy decoding on three short chat prompts. They ran slower on four threads. Both differed from ordinary decoding on the same three of 14 raw completion requests. With an optional CPU backend, both modes matched all 14 requests against that backend’s ordinary baseline. Eight ordinary outputs changed compared with the stock server. Use ordinary decoding for the baseline. Treat speculative decoding as experimental.

On BF16, both TiDAR modes accepted drafts and matched the BF16 baseline on the same three chat prompts with repacking disabled. We verified all 671,096,320 retained BF16 draft-head values against the source tensors. With repacking disabled, both BF16 modes matched 13 of 14 raw completions. Both diverged at output token 20 on the long prompt. On a retest of that prompt alone, the optional backend preserved all 48 ordinary tokens and both modes matched them. The chat checks compare modes within each file. They do not establish equivalence between quantizations or answer quality.

Next we’ll replay the first mismatched tokens and compare scores in BF16 and Q4_K_M. The [GitHub project](https://github.com/JLuethe/snapdragon-x2-zaya-diffusion) includes [per-request results](https://github.com/JLuethe/snapdragon-x2-zaya-diffusion/tree/main/results), [build instructions](https://github.com/JLuethe/snapdragon-x2-zaya-diffusion/blob/main/REPRODUCE.md) and [file checksums](https://github.com/JLuethe/snapdragon-x2-zaya-diffusion/blob/main/results/SHA256SUMS).

## Source and license

The conversion uses [Zyphra’s original checkpoint](https://huggingface.co/Zyphra/ZAYA1.5-8B-Diffusion/tree/78515d407392a24f39c3791254ec3e149de85153) under Apache 2.0. See the [original model card](https://huggingface.co/Zyphra/ZAYA1.5-8B-Diffusion) for training, evaluation and intended use.
