# Why three Q4_K_M completions changed

The stock server and each TiDAR mode picked different tokens on JSON at position 11, prose at position 6 and the long prompt at position 5. Both TiDAR modes agreed with each other. The [original request logs](raw/) preserve these failures.

## A test without speculation

We restored the same prompt state and fed the same token IDs through ordinary decoding with several batch widths. On the [original repacked backend](replay/q4-repack.csv), the most likely token at JSON position 11 changed from 237467 at width 1 to 238237 at width 4. The model saw the same prefix. The only thing we changed was how many positions the backend processed at once.

On the [alternate backend](replay/q4-consistent.csv), all 76 comparisons against width 1 had zero maximum absolute logit difference. This covers 19 positions across the three prefixes at four wider batch sizes.

The stock replay shows a batch-dependent scoring difference without any draft rejection or cache rollback. The probe does not reproduce every server token choice. It cannot rule out additional causes.

## A reproducible workaround

The [alternate CPU backend](../patches/consistent-cpu.patch) uses one-row dot products and the reference attention path. The [server wrapper](../scripts/consistent-server) disables weight repacking. The combination reduces differences between verifying several tokens and generating one at a time. Disabling repacking alone left a [mismatch](norepack/).

Both modes matched the alternate ordinary baseline on token IDs and stop reasons in all [14 raw requests](q4-consistent/) and [three chat requests](q4-consistent-chat/). The chat checks used the [same three tokenized prompts](chat/inputs.json). The rebuilt backend reproduced all 42 raw outputs from the diagnostic build. Sampled peaks were 49.6°C for raw and 51.7°C for chat.

| Mode | Raw matches | Drafts accepted / proposed | Median decode tokens/s |
| --- | ---: | ---: | ---: |
| Ordinary | Reference | — | 31.90 |
| Two-forward | 14/14 | 265 / 1,027 | 11.04 |
| Single-forward | 14/14 | 225 / 1,189 | 7.62 |

Rates exclude the one-token request. The suite repeats one sequence at several output limits. It measures consistency on these inputs, with no guarantee for other prompts, sampling or answer quality.

**The ordinary baseline changes too.** Eight of the 14 ordinary outputs differed from the original server. Its median dropped from 37.50 to 31.90 tokens/s across these requests. Since output lengths also changed, those medians describe the runs and cannot isolate the cost of the patch. Keep the stock server for the original behavior. Use the [opt-in build](../REPRODUCE.md#compare-q4_k_m-with-consistent-cpu-kernels) to study agreement.
