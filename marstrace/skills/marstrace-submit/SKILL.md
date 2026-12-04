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
marstrace hardware   # GPUs, CUDA versions, rates; without a key, the published list
marstrace credit     # balance, and the minimum a job needs to start (needs a key)
```

No `MARSTRACE_API_KEY`, or `api_key_missing`: the user registers at
https://console.marscompute.ai/register (email code or Google; no approval, active at once),
saves the billing profile, adds credit (a fast job needs $100 of balance to start) and
creates a key choosing MarsTrace under Models (`mt_live_...`), then exports it in the shell
that starts the agent. Never ask for the key in the chat. Everything up to the estimate
(the cubin, the manifest, `marstrace check`) works without a key.

## 2. Pick the GPU and get the cubin

| GPU | hardware id | build for |
| --- | --- | --- |
| H200 | `h200` | `sm_90a` |
| B200 | `b200` | `sm_100a` or `sm_100f` |
| B300 | `b300` | `sm_103a` or `sm_103f` (CUDA 12.9 or later) |

```bash
nvcc -cubin -arch=sm_100a -lineinfo -o my-job/k.cubin k.cu         # CUDA C++
marstrace cubin find <kernel-name> --copy-to my-job --as k.cubin   # Triton, torch.compile, TileLang: run it once first
marstrace cubin show my-job/k.cubin                                # the target must match the hardware: sm_90a, sm_100a/f, sm_103a/f
```

CuTeDSL: `mkdir -p <dir>`, compile with `CUTE_DSL_KEEP=cubin CUTE_DSL_DUMP_DIR=<dir>
CUTE_DSL_LINEINFO=1 CUTE_DSL_ARCH=sm_103a`, then `marstrace cubin find <name> --dir <dir>
--copy-to my-job --as k.cubin`. `examples/fa4-forward` compiles FlashAttention-4 without a
GPU and exports its host code; copy its pattern.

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

How the agent launches it: the tracer records kernels launched in its own process.

- **A Python driver** runs as is when it needs only what the GPU host has: Python 3.12,
  torch 2.14.1, triton 3.8.0, nvidia-cutlass-dsl 4.8.1, numpy, safetensors (no network).
- **A compiled host shim** (CuTeDSL `export_to_c`, C++): send its sources and a `build.sh`
  that builds a shared library, and name its C entry and arguments in `intent`, e.g.
  `int fa4_run(int batch, int seqlen, int heads, int headdim, int iters)`. The agent loads
  the library and calls the entry; an executable on its own cannot be traced. The GPU host
  has the CUDA 13.0 toolkit and gcc 13 to build it.

Then check it offline: `marstrace check my-job` (manifest, files, sizes, cubin target).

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
