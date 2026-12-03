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

On `examples/traces/fa4-b300-correction-waits.json` (the correction warps of FA4 on a B300):

```
| role            | rows | row time us |  gap us | wait us | bubble % | per row us |
| Correction Warp |    8 |      2436.8 | 110.336 |   79.68 |      7.8 |     23.752 |

| role            | kind | after                | before                          | count | p50 us | total us | share % |
| Correction Warp |  gap | correction O rescale | correction wait for score stage |    56 |  1.952 |  110.336 |    58.1 |
| Correction Warp | wait | correction O rescale | correction wait for score stage |    56 |  1.248 |   69.504 |    36.6 |
```

Each KV block, the correction warps wait about 1.2 us for the score stage and have a 2 us gap
before that wait: 7.8% of their time. A role traced only by its wait regions reads 100%: its
work is the gaps between them.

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
