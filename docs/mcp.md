# MarsTrace as an MCP server

`marstrace mcp` is a stdio MCP server in the same package as the CLI. An agent hands it a
job directory (the cubin and `marstrace.toml`, whose `intent` is the prompt) and gets back
the trace result as a local `marstrace.json`, which the trace tools (or the CLI, see
[cli.md](cli.md)) read.

## Configuration

Claude Code, with the plugin (it also installs the skills):

```bash
claude plugin marketplace add mars-compute-ai/MarsTrace
claude plugin install marstrace@marscompute
```

Any MCP client (Claude Desktop, Cursor, ...):

```json
{
  "mcpServers": {
    "marstrace": {
      "command": "marstrace",
      "args": ["mcp"],
      "env": {"MARSTRACE_API_KEY": "mt_live_..."}
    }
  }
}
```

The server starts without a key: the local tools work, and a tool that needs the service
answers how to get a key.

## Tools

The usual order is: guide, hardware, (cubin_find), estimate, submit, wait, fetch, then
timeline, bubbles and stats on the fetched file.

| Tool | Arguments (* required) | What it does |
| --- | --- | --- |
| `marstrace_guide` | topic* | the skills: `submit`, `timeline`, `bubbles`, `stats`; full references `remote`, `read` |
| `marstrace_hardware` | | GPUs a job can use, CUDA versions, token rates, agent limits; without a key, the published list |
| `marstrace_credit` | | balance, what running jobs hold, the minimum a job needs |
| `marstrace_cubin_find` | pattern*, dirs, copy_to, pick, copy_as | find a kernel's cubin in Triton, torch.compile, TileLang or given directories, and copy it into a job |
| `marstrace_cubin_show` | binary* | a cubin's target and kernels |
| `marstrace_check` | directory*, hardware, cuda_version | check a job directory offline, without a key: manifest, files, sizes, cubin targets |
| `marstrace_estimate` | directory*, hardware, cuda_version, mode, optimize | upload the job and price it; holds nothing |
| `marstrace_submit` | directory*, accept_cost_at_bounds_usd*, hardware, cuda_version, mode, optimize, idempotency_key | price again and submit; refuses a cost above the one the user accepted |
| `marstrace_jobs` | limit, cursor | the account's jobs, newest first |
| `marstrace_job` | job_id* | one job: status, attempts, usage, charge |
| `marstrace_wait` | job_id*, timeout_seconds | wait until the job ends |
| `marstrace_cancel` | job_id* | stop a job |
| `marstrace_result` | job_id* | the result manifest (quality, reason codes) and a download URL |
| `marstrace_fetch` | job_id*, output | download `marstrace.json` and its manifest, and answer the delivered analysis |
| `marstrace_show` | trace*, options | the low-level viewer on a fetched file (`marstrace show` options) |
| `marstrace_timeline` | trace*, run, block, by, from, to, svg, svg_path, zoom, title | a CTA's lanes and intervals as JSON; with `svg` the image as text, with `svg_path` written to a file |
| `marstrace_bubbles` | trace*, run, top, min | waits and gaps by role, location, iteration, and the longest |
| `marstrace_stats` | trace*, run, top | region and role statistics, overlap, slowest intervals |
| `marstrace_compare` | before*, after*, run, after_run | two trace results compared by region and role |

Every argument, limit and charge is in [protocol.md](protocol.md) and in
`marstrace guide remote`.

## After the fetch

`marstrace_fetch` writes `marstrace-results/<job>/marstrace.json`. Read it with
`marstrace_timeline`, `marstrace_bubbles`, `marstrace_stats` and `marstrace_compare`: they
answer the same JSON as the CLI's `--json`, so a client without a shell (Claude Desktop)
reads traces too. From a shell, the CLI does the same:

```bash
marstrace timeline marstrace-results/<job>/marstrace.json --by role
marstrace bubbles  marstrace-results/<job>/marstrace.json --json
marstrace stats    marstrace-results/<job>/marstrace.json --json
```
