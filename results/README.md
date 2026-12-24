# A16 CPU results • 23 December 2026

**Start with ordinary decoding.** Both TiDAR modes generated and accepted drafts. They took longer on these requests, including the cases with identical outputs. The native server answered “Paris” through the OpenAI-compatible chat endpoint when asked for the capital of France.

ASUS Zenbook A16, Snapdragon X2 Elite Extreme, 48 GB, Omarchy ARM64. GNU 16.1.1, llama.cpp [2aefca1](https://github.com/ggml-org/llama.cpp/commit/2aefca1ff323eda6bf667344c5b63e90704ae706), CPU only, cores 0–3, four threads for both prompt and generation, context 4096, one slot, greedy decoding. Each table covers one pass in fixed order. Rates are llama-server decode tokens per second, excluding prefill. The limit is an output cap. Positions are one-based. No timing claim about the full CPU, GPU or NPU follows from this run.

## Q4_K_M chat template

The [input IDs](chat/inputs.json) come from the upstream Jinja template with thinking disabled and the upstream tokenizer. All three modes produced identical token IDs and stop reasons. These tests check agreement, not answer quality. For example, the sequence reply repeated the numbers. Both speculative modes accepted drafts on every prompt. Peak sampled temperature was 54.6°C.

| Prompt | Limit | Ordinary | Two-forward | Single-forward | First difference (two / single) |
| --- | ---: | ---: | ---: | ---: | --- |
| sequence | 32 | 37.17 | 17.97 | 15.91 | match / match |
| python | 32 | 37.09 | 15.74 | 11.46 | match / match |
| json | 32 | 37.46 | 12.81 | 13.76 | match / match |

## Q4_K_M raw completion stress test

Fourteen requests cover six prompts, including repeated output caps on the same sequence. Both TiDAR modes agree with each other on all 14. Each matches ordinary decoding on 11. The JSON, prose and long-context mismatches persist on the stock server. The [optional CPU workaround](consistency.md) brought both modes to 14/14 against its own baseline. Do not interpret timings on differing outputs as matched speed comparisons. The sequence hit EOS at 12 tokens, so the larger caps did not test every intended boundary. Peak sampled temperature was 49.2°C.

| Prompt | Limit | Ordinary | Two-forward | Single-forward | First difference (two / single) |
| --- | ---: | ---: | ---: | ---: | --- |
| sequence | 32 | 37.12 | 10.48 | 7.20 | match / match |
| python | 32 | 37.79 | 14.86 | 14.72 | match / match |
| json | 32 | 37.23 | 3.40 | 3.29 | 11 / 11 |
| sequence | 1 | — | — | — | match / match |
| sequence | 7 | 36.91 | 19.08 | 13.38 | match / match |
| sequence | 8 | 37.78 | 19.25 | 14.07 | match / match |
| sequence | 15 | 37.20 | 11.32 | 7.87 | match / match |
| sequence | 16 | 37.31 | 11.08 | 7.64 | match / match |
| sequence | 17 | 37.91 | 10.88 | 7.45 | match / match |
| sequence | 128 | 37.50 | 10.50 | 7.21 | match / match |
| prose | 48 | 37.78 | 4.57 | 5.83 | 6 / 6 |
| repeat | 48 | 37.69 | 12.60 | 9.53 | match / match |
| long | 48 | 28.52 | 2.63 | 2.45 | 5 / 5 |
| python | 48 | 39.81 | 16.82 | 16.78 | match / match |

## Q4_K_M repacking control

Disabling CPU repacking moved the JSON divergence earlier. A [fixed-prefix replay](consistency.md) found that batch width alone can change the highest-scoring token.

| Prompt | Limit | Ordinary | Two-forward | Single-forward | First difference (two / single) |
| --- | ---: | ---: | ---: | ---: | --- |
| sequence | 32 | 32.56 | 14.68 | 9.67 | match / match |
| python | 32 | 32.53 | 11.97 | 11.66 | match / match |
| json | 32 | 32.52 | 2.85 | 3.02 | 8 / 8 |

## BF16 reference check

[BF16 request logs](bf16-chat/) use the [same chat inputs](chat/inputs.json) as the Q4_K_M run. Both TiDAR modes accepted drafts on each request and matched the BF16 baseline in token IDs and stop reasons. This checks each mode against its own baseline. The four-thread BF16 run disabled weight repacking to limit memory use. The Q4_K_M chat run used default repacking, so these runs cannot isolate the effect of quantization on speed.

| Prompt | Limit | Ordinary | Two-forward | Single-forward | First difference (two / single) |
| --- | ---: | ---: | ---: | ---: | --- |
| sequence | 32 | 4.55 | 1.53 | 1.31 | match / match |
| python | 32 | 4.55 | 1.80 | 1.62 | match / match |
| json | 32 | 4.54 | 0.82 | 0.60 | match / match |

Peak sampled temperature was 52.1°C. The Q4_K_M upload overlapped part of this check on a separate core. Use these single-pass timings for diagnostics only.

## BF16 raw completions

The [BF16 raw logs](bf16-raw/) use the stock backend with repacking disabled in all modes. Each TiDAR mode matched 13/14 requests. On the 1,801-token prompt, the first 19 tokens matched. At position 20 ordinary decoding chose ID 95727 and both TiDAR modes chose 39715. All three reached the 48-token limit. This divergence also occurs at BF16 precision, at a different position than Q4_K_M.

The guard stopped the single-forward process when AC power disconnected. We resumed at request 13 in a fresh process after power returned and verified the prompt lists and request order. All 42 records are present. The [full check](../REPRODUCE.md#check-raw-bf16-completions) exits with a mismatch on long/48 in both modes.

On a [focused retest](bf16-consistent-long/) with the [alternate backend](consistency.md), all three modes produced the original 48 ordinary tokens and stopped at the limit. Two-forward accepted 17/186 drafts and single-forward accepted 11/217. Only the long prompt was retested on this backend. Peak sampled temperature was 53.1°C.

## Conversion evidence

[Checksums](SHA256SUMS) identify the local artifacts. The 19,119,008,928-byte BF16 conversion preserved all 671,096,320 retained draft-head values bit for bit after vocabulary trimming and transposing W2. The 6,453,351,200-byte Q4_K_M file has 1,166 tensors, block size 16, mask ID 4, a Q8_0 draft output and two F16 Markov matrices. The converter used config.json directly because Transformers 4.57.6 did not recognize ZAYA. It warned about default RoPE, the BOS separator and a duplicate mask ID. The server overrode the control type of token 212. These diagnostics have not been established as causes of divergence.

[Reproduce the runs](../REPRODUCE.md). The per-mode JSONL files record output IDs, stop reasons, draft counts and timings. Both files are available as [experimental downloads](https://huggingface.co/Jpluethe/ZAYA1.5-8B-Diffusion-Snapdragon-X2-GGUF/tree/main).
