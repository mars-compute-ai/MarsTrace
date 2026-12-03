---
name: marstrace-submit
description: Submit a CUDA kernel to MarsTrace to get a timeline of what runs inside it, on a cloud H200, B200 or B300, without a local GPU. Covers choosing the GPU, getting the cubin (nvcc, Triton, torch.compile, TileLang, CuTeDSL), writing marstrace.toml with the intent, keeping the trace within its record budget, estimating the cost, submitting and fetching marstrace.json. Use when the user wants phase durations, warp-role pipelining or bubbles inside a kernel. Through the `marstrace` CLI or its MCP server.
---

# Submit a kernel to MarsTrace

A job is a directory with `marstrace.toml` and the kernel's cubin. An agent on a cloud GPU
places probes in the cubin, runs the launch you describe and returns `marstrace.json`.
The full reference, with every key and limit, is `marstrace guide remote`.

## 1. Check the account

```bash
marstrace hardware   # GPUs you can use, CUDA versions, token rates
marstrace credit     # balance, and the minimum a job needs to start
```

No `MARSTRACE_API_KEY`, or `api_key_missing`: the user registers at
https://console.marscompute.ai, adds credit and creates a MarsTrace key (`mt_live_...`),
then exports it in the shell that starts the agent. Never ask for the key in the chat.

## 2. Pick the GPU and get the cubin

| GPU | hardware id | build for |
| --- | --- | --- |
| H200 | `h200` | `sm_90a` |
| B200 | `b200` | `sm_100a` |
| B300 | `b300` | `sm_103a` (CUDA 12.9 or later) |

```bash
nvcc -cubin -arch=sm_100a -lineinfo -o my-job/k.cubin k.cu         # CUDA C++
marstrace cubin find <kernel-name> --copy-to my-job                # Triton, torch.compile, TileLang: run it once first
marstrace cubin show my-job/k.cubin                                # check the target matches the GPU
```

CuTeDSL: compile with `CUTE_DSL_KEEP=cubin CUTE_DSL_DUMP_DIR=<dir> CUTE_DSL_LINEINFO=1`,
then `marstrace cubin find <name> --dir <dir> --copy-to my-job`.

## 3. Write marstrace.toml

```toml
hardware = "b300"
intent = "time each warp role per KV block in the main loop at batch 4, seqlen 8192, head dim 128"

[workspace]
cubins = ["k.cubin"]
files = ["run.py"]        # a driver that launches the kernel as the user does: the surest way
```

The `intent` is the agent's task: say which kernel, which launch (shapes) and what to time
(phases, warp roles, per-iteration waits). Without a driver, add `source = "src"` or a
`manifest = "launch.json"`; the agent then derives the launch.

## 4. Keep the trace within its budget

A delivered trace holds at most 100,000 records. Say in `intent` how to stay under it:

- **record per warp**, not per thread (32 times fewer records);
- **a window of rows** on big or persistent kernels: one warp per role and the first N CTAs
  (`sass_keep_warps`, `sass_earliest_blocks`), each holding every iteration;
- **few sites per iteration**: an enter and a leave per phase you want timed.

A trace whose rows filled their record ring comes back `partial` with
`record_capacity_reached_possible_wrap`: its early iterations are gone.

## 5. Estimate, submit, fetch

```bash
marstrace estimate my-job          # prices it; show the user the cost at the bounds and get a yes
marstrace submit my-job --wait     # submits, waits, fetches into marstrace-results/<job>/
marstrace fetch <job>              # fetch again later (kept 30 days)
```

A job is charged the agent tokens it used; an `unusable` trace or a failed job without a
result costs nothing. With MCP: `marstrace_estimate`, `marstrace_submit`
(`accept_cost_at_bounds_usd` = the agreed cost), `marstrace_wait`, `marstrace_fetch`.

## 6. Check the result, then read it

`marstrace-results/<job>/result-manifest.json` has `quality` (`usable`, `partial`,
`unusable`) and `reason_codes`. Say any reason code before quoting a number. Then:

- `marstrace-timeline`: draw it;
- `marstrace-bubbles`: find where warps wait;
- `marstrace-stats`: numbers per region and role, and before/after comparisons.
