---
name: marstrace-timeline
description: Draw a MarsTrace trace result (marstrace.json) as a timeline of one CTA, by warp or by warp role, in the terminal or as an SVG/PNG image, with `marstrace timeline`. Shows how the roles of a kernel (load, MMA, softmax, epilogue...) overlap, where tiles or iterations hand over, and where a warp sits with nothing open. Use after a MarsTrace job is fetched, or when the user asks to see or plot a trace.
---

# Draw a trace with `marstrace timeline`

`marstrace timeline` draws one CTA of a trace result: a lane per warp (or per role), time
left to right. It needs no GPU and no network. Check `quality` in `result-manifest.json`
first (skill `marstrace-submit`, step 6).

## Commands

```bash
R=marstrace-results/<job>/marstrace.json
marstrace timeline $R                         # the busiest CTA, a lane per warp, whole lifetime
marstrace timeline $R --by role               # a lane per role (its first warp)
marstrace timeline $R --block 88 --from 53 --to 62    # one CTA, a 9 us window
marstrace timeline $R --svg trace.svg --zoom 53:62    # an image: full lifetime, and the window enlarged below
marstrace timeline $R --png trace.png         # PNG, when cairosvg is installed
marstrace timeline $R --json                  # every interval of the lanes, for computing
```

Over MCP: `marstrace_timeline` (`trace`, `block`, `by`, `from`, `to`; `svg: true` adds the
image, `svg_path` writes it, `zoom: "53:62"`) answers the same JSON.

`--from`/`--to`/`--zoom` count microseconds from the kernel's first record (cycles on an SM
clock). `--run N` picks another run of the file.

## Reading the terminal output

```
Softmax Warp w0     |██████████████████▒▒▒▒▒▒▒████████████████▒▒▒▒▒▒████|
MMA Warp w12        |██████████████████▒▒▒▒▒▒▒████████████████▒▒▒▒▒▒████|
Load Warp w14       |██████████████████▒▒▒▒▒▒█████████████████▒▒▒▒▒▒████|
                    +               +               +               +
                    0               50              100             150  us
```

- `█` and `▒` alternate per iteration of a region (here a tile), so a change of glyph is
  an iteration boundary. Lanes whose boundaries line up run in step.
- `░` is a wait region (a barrier, an mbarrier try-wait); a blank is a **gap**, time with no
  work or wait region open: idle, or work no probe covers.
- `¦` marks the start of an iteration on a period region (a site to its own next pass).
- The legend under the axis names each region, its role and its kind (`work`, `wait`,
  `period`); `kinds inferred from region names` in other commands means the trace did not
  declare them, so check a `wait` against the region's name.

## Reading the image

Each role has one colour; alternate iterations are lighter, and `#N` is the iteration.
Hatched bars are waits, grey track is a gap. With `--zoom`, the dashed box on the full
view is the window drawn below. Look for:

- **a staircase at an iteration boundary**: the roles hand over one after another, as a
  pipeline does; its width is how far the last role trails the first;
- **gaps that line up across roles**: every role waits on the same thing;
- **one role's gaps where others work**: that role is the one held back.

Measure what you see with `marstrace-bubbles` and `marstrace-stats` before you report it.
For the low-level views (per-thread timelines, concurrency, selection tokens from the
console), read `marstrace guide read`.
