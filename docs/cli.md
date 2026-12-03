# Reading a trace with the `marstrace` CLI

Four commands read a trace result: `marstrace.json` of a fetched job, or any trace report
`.json`. They need no GPU, no network and no key. Every one takes `--run N` for another run
of the file and `--json` for output an agent computes with.

The examples below run on `examples/traces/fa4-b300.json`: four CTAs of a FlashAttention-4
forward kernel traced on a B300, with one region per tile for each of five warp roles.

## 1. `marstrace timeline`

Draws one CTA: a lane per warp (default) or per role (`--by role`, the role's first warp),
time left to right.

| Option | Meaning |
| --- | --- |
| `--block B` | the CTA to draw; default the one with the most intervals |
| `--by warp\|role` | a lane per warp, or one per role |
| `--from T --to T` | the window, in µs from the kernel's first record (cycles on an SM clock) |
| `--width N` | terminal columns of time |
| `--color` | colour each role in the terminal |
| `--svg FILE`, `--png FILE` | write an image instead; PNG needs `pip install cairosvg` |
| `--zoom FROM:TO` | with an image, draw that window again below, enlarged |
| `--title TEXT` | the image's title |

```
$ marstrace timeline examples/traces/fa4-b300.json --block 88 --from 53 --to 62 --width 80
block 88, 15 lanes, window 53.0-62.0 us from the kernel start

Softmax Warp w0     |███████████████████████████████▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒|
Softmax Warp w4     |██████████████████████████████████████▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒|
MMA Warp w12        |██████████████████████████████████████▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒|
Load Warp w14       |██████████████████████▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒|
Correction Warp w8  |███████████████████████████████████████████▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒|
Epilogue Warp w13   |██████████████████████████████████████████████████████▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒|
                            +                 +                 +                 +
                            54                56                58                60  us
```

(Some lanes left out here.) `█` and `▒` alternate per iteration, so the change of glyph is
where each role moves to the next tile: load first, then softmax, MMA, correction and the
epilogue last. `░` is a wait region and a blank is a gap.

```bash
marstrace timeline examples/traces/fa4-b300.json --block 88 --by role --zoom 53:62 \
    --svg docs/images/fa4-b300-timeline.svg --title "FlashAttention-4 forward on B300: one CTA, by warp role"
```

draws the image at the top of the README.

## 2. `marstrace bubbles`

Time a warp does not work, summed four ways. A **wait** is time inside a wait region; a
**gap** is time with no work or wait region open.

| Option | Meaning |
| --- | --- |
| `--top N` | rows per list (default 10) |
| `--min T` | ignore bubbles shorter than T µs |

`examples/traces/deepgemm-b300.json` shows clear waits: its epilogue warps wait 4.8 us of a
6.4 us kernel for the tensor memory to fill. A smaller case:

```
$ marstrace bubbles tests/fixtures/fa4-b300-correction-waits.json --top 3
Bubbles by role (gap: no work or wait region open; wait: inside a wait region)
| role            | rows | row time us |  gap us | wait us | bubble % | per row us |
| Correction Warp |    8 |      2436.8 | 110.336 |   79.68 |      7.8 |     23.752 |

Where they sit (largest total first)
| role            | kind |                              after |                                        before | count | p50 us | total us | share % |
| Correction Warp |  gap | correction O rescale: one KV block | correction wait for score stage: one KV block |    56 |  1.952 |  110.336 |    58.1 |
| Correction Warp | wait | correction O rescale: one KV block | correction wait for score stage: one KV block |    56 |  1.248 |   69.504 |    36.6 |
| Correction Warp | wait |                        (row start) | correction wait for score stage: one KV block |     8 |   1.28 |   10.176 |     5.4 |
```

It then lists the bubble time per iteration of each role (first, last and worst
iteration) and the longest single bubbles with their CTA, warp, start and iteration.

## 3. `marstrace stats`

```
$ marstrace stats examples/traces/fa4-b300.json --top 3
Regions (largest total first)
| region               | role            | kind | count | p50 us | p95 us | max us |  total us | share % |
| softmax: one tile    |    Softmax Warp | work |   464 | 44.656 | 76.224 | 82.592 | 19085.504 |    53.4 |
| correction: one tile | Correction Warp | work |   232 | 44.544 | 76.064 | 82.624 |  9515.904 |    26.6 |
...
Roles (iteration: time between starts of the iteration region; work/wait/gap: share of the measured row time)
| role         | rows | iteration region  | iterations/row | iteration p50 us | p95 us | work % | wait % | gap % |
| Softmax Warp |   32 | softmax: one tile |           14.5 |             45.6 | 76.192 |   99.9 |    0.0 |   0.1 |
...
Overlap: in 99.9% of a block's working time two or more roles work at once (4 blocks)
Slowest 3 intervals
| region                     | role          | where           | iteration | at us | duration us |
| epilogue: one tile O store | Epilogue Warp | block 0 warp 13 |         0 |   0.0 |      84.576 |
```

- **Regions**: durations per region; `share %` is the region's part of all interval time,
  summed over rows, so a role with more warps weighs more. Compare durations with `p50`.
- **Roles**: the iteration time (between starts of the role's period region, else its most
  frequent region) and how the role's measured time splits into work, wait and gap.
- **Overlap**: how much of a CTA's working time has two or more roles working at once.
- **Slowest**: the longest intervals, to draw with `timeline --block --from`.

## 4. `marstrace compare`

```
$ marstrace compare before.json after.json
span -1.8%; roles working at once 99.9% -> 99.8% of working time
| region            |      count | p50 before us | p50 after us | p50 change | total before us | total after us |
| softmax: one tile | 464 -> 456 |        44.656 |       44.736 |      +0.2% |       19085.504 |      18924.512 |
...
| role         | iteration p50 before us | after us | change | bubble % before | after |
| Softmax Warp |                    45.6 |     44.8 |  -1.8% |             0.1 |   0.1 |
```

Regions and roles match by name. `--after-run N` picks a run of the second file.

## 5. Region kinds

The commands treat a region as:

- `wait` when the trace declares it so, or when the part of its name before " to " says
  it waits (`wait for S`, `stage wait to TMA issue`, but not `TMA issue to next wait`);
- `period` when it runs from a site to the same site's next pass: one iteration, whatever
  it holds. Periods set the iteration time and are not counted as work;
- `work` otherwise.

The header of every command says whether the kinds were declared or inferred from names.

## 6. `marstrace show`

The low-level viewer: per-site records, per-thread timelines, concurrency, outliers,
selection tokens copied from the console. `marstrace guide read` describes every view.
