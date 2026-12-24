# ZAYA on the Hexagon v81 NPU

This experimental Linux ARM64 configuration offloads the Q8_0 TiDAR draft projection to the Snapdragon X2 NPU. The CPU handles the transformer, Markov corrections and target verification. The Q4_K_M file is unchanged. Ordinary decoding skips the draft projection, so it serves as the CPU control.

## Start on the prepared A16

Connect external power. From the checkout run one command at a time and stop with Ctrl+C.

```sh
./run-zaya --hexagon
./run-zaya --hexagon draft-tidar-sf
./run-zaya --consistent --hexagon
```

The first command uses two-forward TiDAR. The second uses single-forward. The third selects the [optional CPU consistency workaround](results/consistency.md) for two-forward verification. All three serve the OpenAI-compatible API at `http://127.0.0.1:8080/v1`. Use `./run-zaya` for ordinary CPU decoding.

## How to reproduce the setup

1. Build the [pinned TiDAR runtime](REPRODUCE.md#build-the-pinned-runtime) and download the published Q4_K_M GGUF. The test used revision `2aefca1ff323eda6bf667344c5b63e90704ae706`. Use the [guard_a16 function](REPRODUCE.md#a16-validation-runs) from the reproduction guide for the commands below.
2. Check read/write access to `/dev/fastrpc-cdsp` and `/dev/dri/renderD128`. Use a compatible CDSP firmware and the [Dory MSM PRIME FastRPC build](https://github.com/JLuethe/X2-NVIDIA-Nemotron-Labs-Dory2.0/blob/main/HEXAGON.md#x2-fastrpc-allocation-experiment), based on the [Nemotron Decision](https://github.com/JLuethe/snapdragon-x2-nemotron-decision) work. The wrapper uses Dory's sibling `.local/v04/rpc-lib` by default. Set `FASTRPC_LIB` to an absolute directory containing the working `libcdsprpc.so` to override it.
3. Supply the Hexagon SDK and tools 21.0.04. Defaults use the existing QVAC installation at `~/Code/qvac-a16/hexagon-sdk` and its sibling `x86-sysroot`. Override with `HEXAGON_SDK_ROOT`, `HEXAGON_TOOLS_ROOT` and `QEMU_LD_PREFIX` if needed. On this ARM64 host x86-64 SDK tools run through QEMU binfmt. The script builds the v81 DSP library without LTO and compiles the ARM64 plugin against the same ggml sources. SDKs and generated libraries stay local.

```sh
guard_a16 scripts/build-hexagon.sh
guard_a16 scripts/hexagon-server --list-devices
model=models/ZAYA1.5-8B-Diffusion-TiDAR-Q4_K_M.gguf
guard_a16 env GGML_HEXAGON_PROFILE=1 python3 scripts/compare.py "$model" local/htp-profile --chat --server scripts/hexagon-server
python3 scripts/hexagon_profile.py local/htp-profile/draft-tidar.log
python3 scripts/hexagon_profile.py local/htp-profile/draft-tidar-sf.log
```

The [chat prerequisites](REPRODUCE.md#bf16-chat-check) include Jinja2, tokenizers and the pinned template and tokenizer. Choose fresh directories for each run. Profiling enables verbose logs that may contain prompt text. Keep them private. The profile checker only exports operation counts, widths and timing counters.

## What actually ran

With the [three tokenized prompts](results/chat/inputs.json), both speculative modes matched the ordinary CPU run in all token IDs and stop reasons. The [saved request records and counters](results/hexagon-chat/) show 16 two-forward and 17 single-forward HMX W8A8 calls after startup. Each multiplies seven 2,048-element inputs by the 262,147-row draft matrix. The backend reported 544.07 MiB on HTP0. Each mode accepted drafts on all three requests. This small check establishes execution and agreement on those inputs. It does not establish a general speedup or answer quality.

The wrapper uses `-ngl 0` from the caller plus a tensor override for `tidar_output.weight`. This follows the [Qwen4 selective placement approach](https://github.com/JLuethe/S16-Qwen4-35B-A3B/blob/master/accelerators/FOLLOWUP-RESULTS.md). The HTP0 device name alone is insufficient evidence. The checker requires positive cycle counts for the draft matrix after server startup.

## What we ruled out

- With the last transformer block assigned to HTP0, ordinary decoding matched the three chat responses. TiDAR produced incorrect output in that configuration. A larger test with blocks 24 through 39 changed all three ordinary responses.
- With just the last block's expert down projection and the draft head on Hexagon, both speculative modes diverged at JSON token five. The launcher keeps the experts on CPU.
- In a profiled single-block comparison, setting `GGML_HEXAGON_HOSTBUF=0` moved the host compute buffer back to CPU memory. Ordinary decode rose from about 4 to 34 tokens/s. These diagnostic rates apply to that specific block placement.

## Full raw comparison

Build the optional CPU library first. The comparison driver uses the same server wrapper with speculation disabled for its ordinary run. A 128-token microbatch and the tensor override are active in all modes. The reference server wrapper adds `--no-repack` and loads the separate CPU library.

```sh
guard_a16 scripts/build-consistent.sh
guard_a16 env ZAYA_CONSISTENT=1 python3 scripts/compare.py "$model" local/htp-raw --server scripts/hexagon-server --full
python3 scripts/report.py local/htp-raw --check-full
```

In the [14-request run](results/hexagon-consistent/), each TiDAR mode matched the corresponding [consistent CPU results](results/q4-consistent/) on all token IDs and stop reasons. The two-forward run accepted 265/1,027 proposed tokens. Single-forward accepted 227/1,181. Median decode rates across requests with at least two tokens were 34.00 tokens/s for ordinary decoding, 11.44 for two-forward and 7.82 for single-forward. Profiling was off in this run. Peak sampled temperature was 50.9 degrees C.

The CPU consistency workaround changes the ordinary baseline. These results apply to the Q4_K_M file on this machine with greedy sampling. They do not validate BF16, sampled outputs or an all-NPU deployment. A short reply can finish before single-forward drafting starts. Use a multi-token request to check accelerator activity.

## Short chat timing check

The [CPU and hybrid runs](results/hexagon-timing/) used the same file, three prompts, output caps and four host threads with profiling off. The stock CPU run preceded the hybrid run. Each number below is decode tokens per second for one request, excluding prefill. All outputs and stop reasons agreed. Use these observations to plan repeated, interleaved tests. The hybrid wrapper also changes host memory settings and microbatch size.

| Prompt | Ordinary CPU | CPU two-forward | Hybrid two-forward | CPU single-forward | Hybrid single-forward |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sequence | 35.78 | 17.21 | 12.92 | 15.19 | 11.73 |
| Python | 35.66 | 15.05 | 16.52 | 10.95 | 11.96 |
| JSON | 35.65 | 12.26 | 13.37 | 13.15 | 14.26 |

```sh
guard_a16 python3 scripts/compare.py "$model" local/timing-cpu --chat
guard_a16 python3 scripts/compare.py "$model" local/timing-htp --chat --server scripts/hexagon-server
```
