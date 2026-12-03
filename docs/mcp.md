# MarsTrace as an MCP server

`marstrace mcp` is a stdio MCP server in the same package as the CLI. An agent hands it a
job directory (the cubin and `marstrace.toml`, whose `intent` is the prompt) and gets back
the trace result as a local `marstrace.json`. The CLI then reads that file
(`marstrace timeline`, `bubbles`, `stats`, `compare`; see [cli.md](cli.md)).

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

The usual order is: guide, hardware, (cubin_find), estimate, submit, wait, fetch, then the
CLI on the fetched file.

| Tool | Arguments (* required) | What it does |
| --- | --- | --- |
| `marstrace_guide` | topic* | the skills: `submit`, `timeline`, `bubbles`, `stats`; full references `remote`, `read` |
| `marstrace_hardware` | | GPUs a job can use, CUDA versions, token rates, agent limits |
| `marstrace_credit` | | balance, what running jobs hold, the minimum a job needs |
| `marstrace_cubin_find` | pattern*, dirs, copy_to, pick | find a kernel's cubin in Triton, torch.compile, TileLang or given directories, and copy it into a job |
| `marstrace_cubin_show` | binary* | a cubin's target and kernels |
| `marstrace_estimate` | directory*, hardware, cuda_version, mode, optimize | upload the job and price it; holds nothing |
| `marstrace_submit` | directory*, accept_cost_at_bounds_usd*, hardware, cuda_version, mode, optimize, idempotency_key | price again and submit; refuses a cost above the one the user accepted |
| `marstrace_jobs` | limit, cursor | the account's jobs, newest first |
| `marstrace_job` | job_id* | one job: status, attempts, usage, charge |
| `marstrace_wait` | job_id*, timeout_seconds | wait until the job ends |
| `marstrace_cancel` | job_id* | stop a job |
| `marstrace_result` | job_id* | the result manifest (quality, reason codes) and a download URL |
| `marstrace_fetch` | job_id*, output | download `marstrace.json` and its manifest, and answer the delivered analysis |
| `marstrace_show` | trace*, options | the low-level viewer on a fetched file (`marstrace show` options) |

Every argument, limit and charge is in [protocol.md](protocol.md) and in
`marstrace guide remote`.

## After the fetch

`marstrace_fetch` writes `marstrace-results/<job>/marstrace.json`. Run the CLI on it from
the agent's shell:

```bash
marstrace timeline marstrace-results/<job>/marstrace.json --by role
marstrace bubbles  marstrace-results/<job>/marstrace.json --json
marstrace stats    marstrace-results/<job>/marstrace.json --json
```
