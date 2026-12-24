# Short numerical checks on Hexagon v81

The [release gate](NPU-CORRECTNESS.md) remains **23/42** on the archived matched controls. The experiments below isolate an early arithmetic difference and test live rollback. Neither precision policy improved the full ordinary suite. The [later fused projection experiment](NPU-FUSED.md) reached 12/14 in each TiDAR mode. The four-layer two-forward candidate is available through the opt-in terminal chat launcher. The standard defaults, weights and reference tokens are unchanged.

## Long prompt and the first operation

The CPU and passive HTP0 probes consumed the same 1,801 prompt IDs and first sampled ID 231757. CPU chose 237051 next. HTP0 chose 15142. Both matched their archived controls. All 15 HTP0 prompt chunks used tiled Q6_K GET_ROWS with F16 output. The next one-row lookup produced F32. Layer-zero K, V and both recurrent buffers already differed at the first 128-token checkpoint. The [per-chunk relative L2 errors](results/npu/boundary.json) list passive HTP0 versus CPU first and retained embedding versus CPU second. The reducer also checked contiguous KV write indices and exact preservation of every earlier visible row through length 1,802.

Retaining the embedding forced F32 lookup output for every chunk. This changed token 2 to 237051, so this capture is a **separate intervention**. For all 1,802 input rows, an independent Q6_K decoder reproduced the CPU embedding from the original scales and the retained HTP0 embedding from FP16-rounded sub-block scales, byte for byte. On the incremental row alone, 1,675 of 2,048 coordinates differed. This establishes a discrepancy at input lookup before any transformer block. It does not establish that rounding here causes the later ranking reversal.

| Ordinary policy | Exact CPU matches | Long first difference | Sequence first difference |
|---|---:|---:|---:|
| Standard | 11/14 | 2 | None |
| Preserve F32 lookup output | 6/14 | 5 | 11 |
| Disable automatic precision lowering | 5/14 | 5 | 11 |

[All 14 comparisons](results/npu/precision.csv) use zero for agreement. The long case improved in isolation while five sequence limits regressed. Disabling lowering also introduced a prose difference.

## Repacking and accumulation

The [host packer test](scripts/npu/tiles.cpp) runs the pinned ARM repacker and checks logical integer codes and the declared scale and minimum conversions. It covers the first 32 rows and final row of seven tensors, including the first and last expert of both expert matrices. All **608,256 codes** matched. Q4_K and Q6_K scale conversion changed reconstructed values. All 67,584 sampled Q8_0 values matched. These samples do not cover every tensor, padding byte or stride.

[Dot-product controls](results/npu/tiles.csv) reuse the CPU embedding as a fixed vector for all matrices, including experts. For each packed row, compare a serial running sum rounded to half after each F32 fused multiply-add and an F32 running sum with a double reference. The maximum absolute errors were 0.007154 and 0.00000146 respectively. This is an offline sensitivity test. It cannot identify the accumulator inside an HMX instruction or predict the model logits.

## Attention and state

[Layer-zero timeline](results/npu/timeline.csv) compares identical committed input IDs against ordinary HTP0. All four states match at 29. K, V, r and s differ in both TiDAR modes at **30**, before any draft rejection. At 30, the raw Q and K projections in the recurrent buffer already differ by relative L2 of 0.002318 and 0.000723. Those projections precede attention. All 30 history shifts preserved the preceding column exactly. Repeated IDs gave identical raw Q/K and delayed V within each mode. The original checks at lengths 35 and 39 missed that earlier transition. For both modes, the visible prefix remained intact, the real query rows had the expected causal masks and the next target selected the expected recurrent state. Changing all 280 attention calls to HVX in a two-forward probe left the generated IDs and stop unchanged.

The [direct attention fixture](scripts/npu/attention.cpp) used synthetic F32 queries and F16 K/V and masks. It checked 127 through 134 visible positions against a double-precision softmax and weighted sum. Three profiled HVX calls at width 1 gave maximum absolute error 0.00005462. Three HMX calls at width 8 gave 0.00030718 or less. Both passed the preselected 0.005 fixture bound. Changing future K/V rows preserved the first query exactly. Changing a visible value moved it. This does not validate all model attention inputs or all 40 layers.

## Live rollback

[Sixteen live cases](results/npu/rollback.csv) cover acceptance lengths 0 through 7 in each TiDAR mode on one uncached sequence prompt. A private library injects the first proposal using the known prefix and one deliberately wrong draft ID for rejection. The target, sampler, acceptance logic and state updates run normally. The first single-forward experiment missed the post-verification hook and is excluded. The reducer requires the injection and acceptance records.

Every case selected the requested length. The next target input matched the emitted correction or bonus. The selected layer-zero r/s bytes, committed KV prefix, next write index and next causal mask passed. All 16 completions reproduced their own unmodified TiDAR control through the 15-token limit, including its disagreement with CPU. This covers the live output-limit path. Forced EOS, next-logit equality and all-layer state comparisons remain open.

## Flat lookup and shutdown failure

The [standalone flat Q6_K fixture](scripts/npu/lookup.cpp) used the 16 distinct IDs in the long probe. All 376,832 coordinates matched CPU across widths 1, 7, 8, 16, 24 and 128 with six timed HTP0 flat lookups.

A separate full-model experiment added a 440,406,960-byte flat copy of the original input table while retaining the tiled tied output projection. Its captured embedding bytes matched CPU, yet token 2 differed. **This run failed during shutdown and is excluded from successful trials.** The stack went from scheduler destruction through an added synchronization call into Hexagon session flushing. The backend handle can already be destroyed at that point. FastRPC references returned to zero. Device tests stopped.

The cleanup code now frees the owned buffer and context without synchronizing through the stale handle. The [CPU lifecycle test](scripts/npu/cleanup.cpp) passed with the backend destroyed before scheduler cleanup. Hardware teardown is unverified. Keep this diagnostic outside normal launches. No model or firmware changes are needed for the offline tests.

## Reproduction

Use the pinned [build and safety procedure](NPU-PLAN.md#short-device-checks). Run one command at a time. Stop after any guard or hardware error. Check references and the preceding result before starting a device probe. Scripts below assume the existing safe plugin, original GGUF and archived controls. Use unique labels in a fresh workspace. Raw inputs, SDK files, libraries, logs and captures stay local.

```bash
python3 -m unittest discover -s tests
scripts/npu/cleanup.sh
base=(--target resident --strict --sampling --layout --math fp16)
seq=(--raw-sequence --tokens 15 --timeline)
python3 scripts/npu/run.py boundary-cpu --target cpu --boundary --keep-embedding
python3 scripts/npu/run.py boundary-htp "${base[@]}" --boundary
python3 scripts/npu/run.py boundary-keep "${base[@]}" --boundary --keep-embedding
python3 scripts/npu/run.py protect-ar "${base[@]}" --raw --embedding-f32
python3 scripts/npu/run.py native-ar "${base[@]}" --raw --no-lower
scripts/npu/tiles.sh
scripts/npu/attention.sh
scripts/npu/attention.sh --lookup
python3 scripts/npu/run.py timeline-none "${base[@]}" "${seq[@]}"
python3 scripts/npu/run.py timeline-draft-tidar "${base[@]}" "${seq[@]}" --mode draft-tidar
python3 scripts/npu/run.py timeline-draft-tidar-sf "${base[@]}" "${seq[@]}" --mode draft-tidar-sf
python3 scripts/npu/run.py hvx-attn-tf "${base[@]}" "${seq[@]}" --mode draft-tidar --hvx-attention
python3 ../snapdragon-x2-hexengine-lab/scripts/guard.py --monitor-memory --stop-c 75 --growth-gib 1 --seconds 90 -- taskset -c 0-3 python3 scripts/npu/rollback.py
python3 scripts/npu/run.py injected-tf "${base[@]}" "${seq[@]}" --mode draft-tidar --rollback
python3 scripts/npu/run.py injected-sf-post "${base[@]}" "${seq[@]}" --mode draft-tidar-sf --rollback
python3 -m scripts.npu.boundary
python3 -m scripts.npu.precision
python3 -m scripts.npu.timeline
python3 -m scripts.npu.rollback_report
```

The [layer-zero replay](NPU-LAYER0.md) now covers scaling, normalization and Q/K/V on matched inputs. Keep the two independent questions separate. Which arithmetic change reverses the long-prompt margin, and which batch-sensitive operation changes the first post-prefill state? A custom kernel needs evidence of a reproducible improvement before promotion.
