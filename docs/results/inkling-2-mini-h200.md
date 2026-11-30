# Inkling 2 Mini on H200

These are measurements from 2026-11-23 UTC on one eight-GPU H200 host serving
`thinkingmachines/Inkling-2-Mini` in SGLang's Inkling 2 image. The host has 141 GB per
GPU, 192 vCPUs and 3 TB of host memory; its CPU frequency governor read `powersave`, and
the tenant could not change it. The arena's inputs and engine settings are in
[`examples/arena_inputs/inkling2mini`](https://github.com/latent-to/cacheon/blob/main/examples/arena_inputs/inkling2mini/README.md).
The runs chose the lane and its sealed options. They are not a stock reference, a crown or
a serving claim.

## Lane width

SPEED-Bench `throughput_1k` ran at temperature 1 with 1,024 output tokens. Each cell gives
per-user tokens/s (1,000 divided by the median time per output token), then output
tokens/s per GPU, at each client concurrency C:

| SGLang lane | C=1 | C=4 | C=16 | C=32 | C=64 |
|---|---|---|---|---|---|
| TP1, DSpark | 350 / 314 | 162 / 590 | 97 / 1,331 | 64 / 1,680 | 48 / 2,457 |
| TP2, DSpark | 398 / 197 | 296 / 502 | 171 / 1,128 | 113 / 1,537 | 78 / 1,958 |
| TP4, DSpark | 508 / 115 | 336 / 305 | 244 / 782 | 157 / 1,034 | 114 / 1,437 |
| TP1, no speculation | 178 / 174 | 127 / 495 | 57 / 878 | 48 / 1,373 | 37 / 2,023 |

DSpark doubles single-stream speed. At about 113 tokens/s per user, a TP2 lane serves 7%
more per GPU than TP4. TP1 has already dropped to 97 tokens/s per user at 16 streams. TP2
also leaves four lanes on the node.

## Agent replay

AIPerf replayed the AgentX 256K traces with their recorded pauses for 900 s on four TP2
lanes at a time. Two lanes ran SGLang's default pools. The other two ran the sealed options:
93% of device memory, the sliding-window pool at 5% of the full-attention pool, and a
host tier at twice the device pool. That gives 4.56M full-attention tokens per lane
against 3.83M, plus 149 GB of full-attention host cache per rank.

Per-user speed is output tokens over time to first token plus decode time.

| Lane | Sessions per GPU | Calls | Per-user p50 / p10 | TTFT p50 / p95 | Prompt mean | Output mean | Prefix hit | Output tokens/s per GPU |
|---|---:|---:|---|---|---:|---:|---:|---:|
| default | 20 | 572 | 34 / 19 | 0.34 / 4.9 s | 99.6K | 913 | 88.3% | 282 |
| sealed | 20 | 676 | 39 / 19 | 0.31 / 4.5 s | 91.8K | 787 | 90.9% | 289 |
| default | 30 | 636 | 19 / 10 | 0.46 / 9.2 s | 77.5K | 723 | 82.0% | 247 |
| sealed | 30 | 757 | 29 / 16 | 0.36 / 4.0 s | 86.8K | 684 | 90.3% | 279 |

On agent traffic a lane runs far below its SPEED-Bench curve.

## Slot checks

`cacheon check` ran each control in the qualification image on one two-GPU lane, with the
kit's engine options and its 16 development requests. The eager audit role ran first, then
the graphs-on role.

| Control | Target | Audit role | Graphs-on role | Wall time |
|---|---|---|---|---:|
| MoE identity (`miner_node_identity`) | `model.layers.*.mlp` | PASS: 1,752 calls graded, bitwise equal to stock | node called inside CUDA-graph capture on both ranks | 21 min |
| Cache identity, a subclass that calls stock | `tree_cache` | PASS: 32 requests graded by content | served every request on both ranks | 8 min |
| Wrong MoE (`miner_node_wrong`) | `model.layers.*.mlp` | FAIL at the first graded call on each rank, score 0 against the bar | not run | 3 min |
| Decoder-layer identity | `model.layers.*` | PASS: 1,656 calls graded, bitwise equal to stock | node called inside CUDA-graph capture on both ranks | 24 min |
| Layer-part identity: attention, its input norms, `mlp_norm`, both short convolutions, `model.norm`, `model.embed_norm` | ten addresses | PASS: 5,122 calls graded, bitwise equal to stock | all ten called inside capture on both ranks | 39 min |
| Attention-internal identity: `qkvr`, `wo_ud`, `k_sconv`, `v_sconv`, `attn.attn`, `rel_logits_proj` | `model.layers.*.attn.*` | PASS: 4,140 calls graded, bitwise equal to stock | all six called inside capture on both ranks | 14 min |
| Whole-model identity | `model` | PASS: 26 calls graded, bitwise equal to stock | node called inside capture on both ranks | 9 min |
| Wrong window cache: local attention negates the window K/V rows it wrote | `model.layers.*.attn` | FAIL at the first graded call, score 0 | not run | 3 min |
| Wrong residual: a decoder layer negates its new partial | `model.layers.*` | FAIL at the first graded call, score 0 | not run | 3 min |
| Wrong closed block: a decoder layer negates a closed block in place | `model.layers.*` | FAIL at the first graded call, score 0 | not run | 3 min |
| Wrong loop message: a later-pass layer negates a message in place | `model.layers.*` | FAIL: 4 of 40 graded calls, worst score 0.0002 | not run | 4 min |
| Wrong visit convolution: a later-pass layer negates its visit's convolution rows | `model.layers.*` | FAIL: one window per rank scored 0.70 against the 0.75 bar | not run | 11 min |
| Queue order (`miner_prefill_scheduler`) | `queue_order` | not audited | ordered the waiting queue on both ranks | 4 min |
| Pass-through of `_should_defer_prefill`, `check_decode_mem` and `retract_decode` | `engine` | not audited | all three bound; the first two called on both ranks | 4 min |

Retraction never ran, because these requests never filled the KV pool.

The audit role grades every call of an audited node. The identity control spent 17 of its
21 minutes there. Every graded call of an Inkling 2 node also keeps every layer visit's
convolution rows, every layer's window-cache rows at the call's write locations and the
attention-residual state, so the layer-part control took 39 minutes. A call writes one visit's convolution rows, and the other visits'
unchanged rows count toward the same window, which is why the wrong visit-convolution control
scored 0.70 rather than 0.

## Policy 24 stock lifetimes

Measured 2026-11-29 UTC on a third eight-GPU H200 host (192 vCPUs, 2 TB of host
memory), four TP2 lanes at a time, in the qualification image with the arena's sealed
engine options and workload: 163 recorded coding-agent conversations of 12 turns at
temperature 1, each turn's generated tokens fed into the next prompt and every sampled
token the request's seeded pick. A lifetime replays 115 conversations at 8 streams, then
48 others at 6 streams, with the caches flushed in between. One stock lifetime takes
about 19 minutes: 3 to boot from the runtime seed (12 without it) and 16 to replay.

| Load | Stock lifetimes | Scored span | Per-user decode p50 | Decode p10 | TTFT p95 | Stall p99 |
|---|---:|---|---|---|---|---|
| 8 streams | 5 | 695 to 702 s | 120.2 to 125.3 tok/s | 29.4 to 31.9 tok/s | 2.38 to 2.46 s | 4.6 to 5.7 s |
| 6 streams | 5 | 214.8 to 217.7 s | 176.1 to 185.1 tok/s | 71.2 to 81.0 tok/s | 1.76 to 1.94 s | 3.1 to 3.6 s |

The span's log standard deviation across the five is 0.4% at 8 streams and 0.6% at 6. The
previous image, which samples without the request's seed, ran 2.4% and 1.5% shorter.

The sealed floors follow from the lowest stock lifetime: decode p50 at 0.9 of it (108
tok/s at 8 streams, 158 at 6), decode p10 at 0.8 of it (23 and 56), and the stall bound
at 1.25 times the highest stock p99, rounded to half a second (7 s). The 3 s TTFT bound
is the service contract's; stock's highest p95 is 2.46 s.

## Policy 24 quality controls

The pristine stock engine scored 256 turns (234 graded tokens each on average) of seven
retained lifetimes on the same host and workload: three stock, two boots of a faster
engine bundle, a control that sharpens the output logits to raise draft acceptance
(about 5% faster than stock), and the first stock lifetime's text under other seeds. The
residual is the mean over graded tokens of the teacher's surprise minus its entropy, the
tail columns count tokens the teacher gave more than 2 nats, and the pick column is the
share of served tokens that are not its seeded pick, each against the first stock lifetime.

| Lifetime | Entropy residual | Tail rate (difference) | Tail excess (difference) | Pick mismatch (difference) |
|---|---|---|---|---|
| stock, first lane | +0.006 ± 0.003 | baseline: 5.0% of tokens | baseline: 0.069 nats a token | baseline: 1.30% of tokens |
| stock, second lane | +0.005 ± 0.003 | -0.002 ± 0.004 | -0.002 ± 0.007 | +0.0007 ± 0.0013 |
| stock, later boot | +0.004 ± 0.003 | +0.005 ± 0.004 | +0.004 ± 0.007 | +0.0016 ± 0.0014 |
| faster bundle, first boot | +0.001 ± 0.003 | +0.001 ± 0.004 | +0.001 ± 0.006 | +0.0020 ± 0.0013 |
| faster bundle, second boot | +0.008 ± 0.003 | +0.004 ± 0.004 | +0.003 ± 0.007 | +0.0027 ± 0.0014 |
| sharpened logits | -0.064 ± 0.005 | -0.052 ± 0.003 | -0.079 ± 0.005 | +0.0237 ± 0.0023 |
| stock text under other seeds | +0.006 ± 0.003 | 0 | 0 | +0.1535 ± 0.0065 |

Each ± is one standard error over the 256 turns; the sealed check scores 128. A two-sided
limit is five standard errors of the noisiest honest lifetime on a 128-turn panel, rounded
up to 0.005: 0.02 on the residual, 0.03 on the tail rate, 0.055 on the tail excess. The
one-sided pick limit adds the largest honest mean difference: 0.015. On both panels every
honest lifetime stayed inside all four limits, the sharpened control failed all four, and
the text under other seeds failed the pick limit alone. A candidate passes when its mean
plus two standard errors is inside a limit: a residual shift under about 0.012 passes.

The mean pick limit passes a lifetime with a few turns of such text, so `pick_excess`
grades each turn's misses beyond half of what a fresh draw of it would miss: zero on all
but 12 of the 1,280 honest turns (1.3 tokens at most), 17 tokens on average on the text
under other seeds. Its limit is 0.1 on the 128-turn mean, which one turn alone crosses
above 4.3 tokens. Replacing 1%, 2% and 3% of an honest lifetime's turns with that text
failed 64%, 87% and 96% of 4,000 drawn panels (about 3%, 13% and 27% under the mean pick
limit), and no honest panel failed. On the production evaluator's first panel, 128 turns
of the faster bundle and two stock lifetimes, every turn scored zero.
