---
name: marstrace-stats
description: Read the numbers of a MarsTrace trace result (marstrace.json) with `marstrace stats` - duration distribution of every region, iteration time and work/wait/gap share per warp role, how much the roles overlap, the slowest intervals - and compare two traces (before and after a change) with `marstrace compare`. Use when the user asks how long phases take, whether a change helped, or for numbers to back a claim about a kernel.
---

# Numbers and comparisons with `marstrace stats` and `marstrace compare`

## Statistics of one trace

```bash
marstrace stats marstrace-results/<job>/marstrace.json            # tables
marstrace stats <result> --top 20                                  # 20 slowest intervals
marstrace stats <result> --json                                    # for computing
```

Over MCP: `marstrace_stats` (`trace`, `top`) and `marstrace_compare` (`before`, `after`)
answer the same JSON.

```
| region            | role         | kind | count | p50 us | p95 us | max us | total us | share % |
| softmax: one tile | Softmax Warp | work |   464 | 44.656 | 76.224 | 82.592 | 19085.5  |    53.4 |

| role         | rows | iteration region  | iterations/row | iteration p50 us | p95 us | work % | wait % | gap % |
| Softmax Warp |   32 | softmax: one tile |           14.5 |             45.6 | 76.192 |   99.9 |    0.0 |   0.1 |

Overlap: in 99.9% of a block's working time two or more roles work at once (4 blocks)
```

- **Regions**: each region's interval count and duration percentiles. `share %` is its part
  of all recorded interval time, summed over rows: a role with 32 warps (softmax) outweighs one
  with 4 (MMA) at the same duration. Compare durations with `p50`, not with `share %`. A p95 far above p50
  means uneven iterations (variable tile sizes, a slow path): find them in **Slowest**.
- **Roles**: the iteration time is the time between starts of the role's iteration region
  (its period region, else its most frequent one). `work/wait/gap %` split the role's
  measured time; `wait` and `gap` are what `marstrace bubbles` breaks down.
- **Overlap**: the share of a CTA's working time during which two or more roles work at
  once. Near 100% is a pipeline that overlaps its roles; low means the roles take turns.
  Per role, how much of its work overlaps another role's.
- **Slowest**: the longest intervals with their CTA, warp and start; draw them with
  `marstrace timeline --block <b> --from <t>`.

Units: `us` on the GPU clock, `cycles` on an SM clock. Rows are warps on a warp-level trace.

## Compare two traces

```bash
marstrace compare before/marstrace.json after/marstrace.json
marstrace compare before.json after.json --json
```

It matches regions and roles by name and prints, for each, count, p50 and total before
and after with the change, the kernel span change, each role's iteration time and bubble
share, and the overlap before and after.

- **Compare like with like**: same launch shape, same GPU, same probes. A region missing on
  one side has blank cells; a different `count` means the iterations or rows differ, so
  compare p50, not totals.
- **A change smaller than the spread is noise.** Two traces of the same build differ by a
  few percent; ask for repeated runs before calling a 2% change a gain.
- **Say what moved**: "MMA iteration p50 45.6 to 41.2 us (-9.6%), softmax bubble 3.1% to
  1.0%", not "it is faster".
