# Sample trace results

Real MarsTrace results, cut to a few CTAs so they stay small. Every `marstrace` reading
command works on them without a key.

| File | Kernel | What it shows |
| --- | --- | --- |
| `fa4-b300.json` | FlashAttention-4 forward, causal, on a B300 (batch 4, seqlen 8192, 16 heads, head dim 128) | four CTAs, one region per tile for each of five warp roles: the pipeline and its tile handovers. Drawn at the top of the README |
| `fa4-b300-other-ctas.json` | the same run | four other CTAs, to try `marstrace compare` |
| `deepgemm-b300.json` | DeepGEMM FP8 GEMM (m 512, n 7168) on a B300 | sixteen CTAs with wait regions for every role: the epilogue spends most of its time waiting for the tensor memory to fill, the clearest `marstrace bubbles` demo |
| `fa4-b300.result-manifest.json` | the FA4 job | the quality and reason codes the job delivered, to practise gating a result |

`fa4-b300.json` also carries the analysis the job delivered (`marstrace show
examples/traces/fa4-b300.json --analysis`). The analysis and the manifest describe the whole
run, all 148 CTAs, while the file keeps the records of four, so its size and digest differ
from the manifest's. `examples/fa4-forward` is the job directory that prepares this kernel.
