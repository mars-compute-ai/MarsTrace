---
name: marstrace-bubbles
description: Find the bubbles in a MarsTrace trace result (marstrace.json) with `marstrace bubbles` - time warps spend waiting (in a wait region) or with nothing open (a gap) - summed by warp role, by where they sit (between which regions), by iteration, and the longest single ones; then judge which role holds the pipeline back. Use when the user asks where a kernel stalls, why a pipeline does not overlap, or what limits a kernel's speed.
---

# Find the bubbles with `marstrace bubbles`

A **bubble** is time a warp does not work:

- **wait**: inside a region whose kind is `wait` (a barrier, an mbarrier try-wait, a stage
  wait);
- **gap**: no work or wait region open: idle, or work the probes do not cover.

## Command

```bash
marstrace bubbles marstrace-results/<job>/marstrace.json           # tables
marstrace bubbles <result> --top 20 --min 0.5                       # 20 rows per list, bubbles of 0.5 us or more
marstrace bubbles <result> --json                                   # the same, plus every iteration
```

Over MCP: `marstrace_bubbles` (`trace`, `top`, `min`) answers the same JSON.

## Reading it, top to bottom

On `examples/traces/deepgemm-b300.json` (DeepGEMM FP8 GEMM on a B300, sixteen CTAs):

```
| role            | rows | row time us | gap us | wait us | bubble % | per row us |
| TMA Warp        |   16 |      51.808 | 15.552 |  36.256 |    100.0 |      3.238 |
| MMA Warp        |    8 |      30.656 | 15.072 |   13.76 |     94.1 |      3.604 |
| Epilogue Warp   |   64 |      377.12 |  1.344 | 308.672 |     82.2 |      4.844 |

| role          | kind | after       | before             | count | p50 us | total us | share % |
| Epilogue Warp | wait | (row start) | epi_wait_tmem_full |    64 |  4.784 |  308.672 |    69.1 |
| TMA Warp      | wait | tma_wait_empty | tma_wait_empty  |   240 |   0.16 |   35.808 |     8.0 |
```

Here the epilogue warps spend 4.8 us of a 6.4 us kernel waiting for the tensor memory to fill:
they wait on the MMA, which itself waits on the loads. A role traced only by its wait regions
(the TMA warp here) reads 100%: its work is the gaps between them.

1. **By role, `bubble %`**: the share of a role's measured time that is gap or wait. A few
   percent is a busy role; tens of percent is a role that stalls. Compare roles: the one
   with the least bubble time is usually the one the others wait for.
2. **Where they sit**: each row is a bubble kind between two regions (`after` the first,
   `before` the second), with its count and total. The top rows hold most of the time. A
   wait before a compute region is that role waiting for data; a wait before a load is
   the producer waiting for a free buffer.
3. **By iteration**: first, last and worst iteration per role. Bubbles that grow toward
   the end point at a tail or a running-out of work; bubbles only in the first iteration
   point at a prologue.
4. **Longest**: single bubbles with their CTA, warp, start time and iteration; draw that
   window with `marstrace timeline --block <b> --from <t> --to <t+...>`.

## Judging the bottleneck

- A role with **near-zero bubbles while others wait on it** limits the kernel: speeding it
  up (or giving it more warps) shortens everyone's wait.
- **Gaps you cannot name** mean the probes miss part of the work: ask for a trace with a
  region around it before calling it idle.
- **Waits shorter than a microsecond per iteration** on a long iteration are pipelining
  working as meant; report them, do not chase them.

Report a bubble as a measurement: the role, the region pair, count, p50, total and share,
and the time unit. Then say what would explain it and which trace or profile would tell the
explanations apart.
