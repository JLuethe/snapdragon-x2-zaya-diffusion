# ZAYA 1.5 Diffusion on Snapdragon X2

Can a Snapdragon X2 Elite Extreme finish a coding request faster by drafting and verifying several tokens at once? This independent project compares ordinary decoding with two TiDAR self-speculative modes on a 48 GB ASUS Zenbook A16 running ARM64 Linux.

**Experimental weights** · [Q4_K_M (6.45 GB)](https://huggingface.co/Jpluethe/ZAYA1.5-8B-Diffusion-Snapdragon-X2-GGUF/resolve/main/ZAYA1.5-8B-Diffusion-TiDAR-Q4_K_M.gguf?download=true) · [BF16 reference (19.12 GB)](https://huggingface.co/Jpluethe/ZAYA1.5-8B-Diffusion-Snapdragon-X2-GGUF/resolve/main/ZAYA1.5-8B-Diffusion-TiDAR-BF16.gguf?download=true) · [SHA-256](results/SHA256SUMS) · [Run instructions](REPRODUCE.md#download-one-published-gguf)

Start with Q4_K_M and ordinary decoding. Both TiDAR modes matched their respective baseline on three short chat prompts for each file. On raw Q4_K_M requests, each mode matched 11/14 with the stock server and 14/14 with the [optional CPU workaround](results/consistency.md). The workaround also changed eight ordinary outputs. In the [BF16 raw tests](results/README.md#bf16-raw-completions), both modes matched 13/14. The long prompt diverged at token 20. Both modes matched on a focused retest with the workaround.

## How ZAYA runs on Snapdragon

[![Pip shows how ZAYA checks seven guesses, prepares 16 blanks for the next draft and runs on Snapdragon X2.](graphics/zaya-on-snapdragon.png)](graphics/zaya-on-snapdragon.png)

Pip’s story takes a turn at “a”. ZAYA keeps three guesses, adds “two” as the fourth token, then uses positions 5 through 11 for the next seven guesses.

[Full-size infographic (2880 × 1800)](graphics/zaya-on-snapdragon.png) · [Printable PDF](graphics/zaya-on-snapdragon.pdf) · [Editable SVG](graphics/zaya-on-snapdragon.svg) · [Pip, our project mascot](graphics/pip.png) · [Zyphra’s explanation of single-forward decoding](https://www.zyphra.com/our-work/zaya1.5-8b-diffusion)

[CPU build and test instructions](REPRODUCE.md) · [Experiment plan](PLAN.md) · [Hugging Face model card](https://huggingface.co/Jpluethe/ZAYA1.5-8B-Diffusion-Snapdragon-X2-GGUF) · [Upstream model](https://huggingface.co/Zyphra/ZAYA1.5-8B-Diffusion)

**[First CPU results](results/README.md) • 23 December 2026** — The ARM64 server runs all three modes. On four lower-frequency cores, ordinary decoding reached 37.1–37.5 tokens/s on three short chat prompts. Both TiDAR modes matched those outputs and ran slower. These rates are for Q4_K_M. The BF16 run used different repacking settings.

## Primary engineering goal — ZAYA on Hexagon v81

[Plan and build](NPU-PLAN.md) · [Checklist](NPU-PROGRESS.md) · [Execution design](NPU-ARCHITECTURE.md) · [Compatibility](NPU-COMPATIBILITY.md) · [Measurements](NPU-BENCHMARKS.md) · [Blockers](NPU-BLOCKERS.md)

The experimental `./run-zaya --npu-only` launcher rejects CPU graph computation and host sampling. Short hardware probes recorded all forty blocks and greedy selection on HTP0 in ordinary and both TiDAR modes. Raw completions still diverge. Full numerical correctness and zero host model computation remain open. The twelve performance cores are faster on the current chat benchmark.

The rebuilt single-attempt plugins passed [five post-reboot probes](NPU-PROGRESS.md#post-reboot-validation). The original mapping failure remains unexplained. Throughput measurements predate the rebuild.

### Projection-only hybrid

Use `./run-zaya --hexagon` on the prepared A16 for hybrid inference. Hexagon runs the TiDAR draft projection and Oryon verifies the candidates. Both speculative modes matched the ordinary CPU output on three short chat prompts. [Setup, measured operations and limitations](HEXAGON.md)

## Run on the prepared A16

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

1. Check whether a narrower CPU change can keep agreement while preserving the stock ordinary outputs.
2. Compare BF16 and Q4_K_M under matched settings. Check longer chat prompts and exact output boundaries.
3. Compare the Hexagon draft projection with the CPU on longer prompts, measuring acceptance, latency and energy.
4. Update the experimental release notes as the comparison expands.

## License

The [MIT license](LICENSE) covers original project code and documentation. Zyphra distributes the [source weights](https://huggingface.co/Zyphra/ZAYA1.5-8B-Diffusion) under Apache 2.0. Third-party software and weights retain their own terms.
