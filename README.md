# ZAYA 1.5 Diffusion on Snapdragon X2

Can a Snapdragon X2 Elite Extreme finish a coding request faster by drafting and verifying several tokens at once? This independent project compares ordinary decoding with two TiDAR self-speculative modes on a 48 GB ASUS Zenbook A16 running ARM64 Linux.

[CPU build and test instructions](REPRODUCE.md) · [Experiment plan](PLAN.md) · [Model releases](https://huggingface.co/Jpluethe/ZAYA1.5-8B-Diffusion-Snapdragon-X2-GGUF) · [Upstream model](https://huggingface.co/Zyphra/ZAYA1.5-8B-Diffusion)

**Status • 23 December 2026** — The native ARM64 server and quantizer compile at commit `2aefca1`. The server advertises both TiDAR modes. Conversion and A16 inference benchmarks are pending. There are no published Snapdragon weights or speed claims yet.

## Check the weights

The [official Q4_K_M](https://huggingface.co/Zyphra/ZAYA1.5-8B-Diffusion-GGUF/tree/6f93f2b4b308c3337f4b2bd29a1c5627e3115c6a) contains 1,163 tensors. Its header lacks `tidar_output.weight`, `markov_w1.weight`, `markov_w2.weight` and `zaya1.block_size`. This file cannot exercise the draft path in the [reviewed llama.cpp implementation](https://github.com/ggml-org/llama.cpp/pull/35031).

Run with Python 3.10+ and its standard library. The first command requests only the first 16 MiB of the pinned file. The second accepts a local GGUF v3 file.

```sh
python3 scripts/check_heads.py
python3 scripts/check_heads.py models/zaya-tidar-q4_k_m.gguf
```

The first command should exit 1 for the inspected revision. Exit 0 means the expected names, architecture, block size and head dimensions passed. Numerical correctness and actual drafting still require runtime tests. The checker stops if the header exceeds 16 MiB.

## Next steps

1. **Done.** Built the [pinned TiDAR branch](PLAN.md) in isolation on ARM64 and checked both server switches.
2. Convert the original checkpoint with the diffusion heads intact. Check the BF16 and Q4_K_M headers, loader output and hashes.
3. Run one CPU request per mode with identical weights. Confirm that both speculative modes attempt and verify drafts.
4. Compare greedy token IDs and stop reasons, including rejected drafts and repeated requests. Resolve discrepancies before timing.
5. Measure elapsed time per request, committed tokens per cycle, acceptance, memory and thermals. Report slowdowns as well as wins.
6. Profile the largest cost before testing Hexagon or Adreno. Publish validated weights with provenance, checksums and reproduction instructions.

## License

The [MIT license](LICENSE) covers original project code and documentation. Zyphra distributes the [source weights](https://huggingface.co/Zyphra/ZAYA1.5-8B-Diffusion) under Apache 2.0. Third-party software and weights retain their own terms.
