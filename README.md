# MarsTrace

See what runs inside your CUDA kernel, warp by warp, on cloud H200, B200 and B300 GPUs, from your coding agent.

[中文](README.zh.md)

![FlashAttention-4 forward on a B300: one CTA's warp roles over time](docs/images/fa4-b300-timeline.svg)

*A real MarsTrace result: FlashAttention-4 on a B300. Each warp role works through 16 tiles; the zoom shows the roles handing over from tile #0 to #1 one after another, with small gaps between tiles. Drawn by `marstrace timeline`.*

## What it does

- **Traces inside the kernel**: your agent sends a cubin and a prompt; an agent on a cloud GPU places probes and returns a per-warp timeline. No local GPU needed.
- **Draws it**: `marstrace timeline` in the terminal, or as SVG/PNG.
- **Finds bubbles**: `marstrace bubbles` sums waits and gaps by warp role, location and iteration.
- **Measures**: `marstrace stats` gives region durations, iteration times and role overlap; `marstrace compare` diffs two traces.
- **Built for agents**: an MCP server, `--json` on every command, and skills that teach the workflow.

## Quick start

1. Get a MarsTrace key (`mt_live_...`) at [console.marscompute.ai](https://console.marscompute.ai/register) ([steps](docs/account.md)). MarsTrace is in early access: jobs run once your workspace is enabled.
2. Install and set the key:
   ```bash
   pip install 'git+https://github.com/mars-compute-ai/MarsTrace@v0.3.3'
   export MARSTRACE_API_KEY=mt_live_...
   ```
3. Connect your agent (below), then ask it, e.g. *"Trace `flash_fwd` in `src/attn.py` on a B300 at seqlen 8192 and show me where each warp role waits."*
4. Read the result:
   ```bash
   marstrace timeline marstrace-results/<job>/marstrace.json --by role
   marstrace bubbles  marstrace-results/<job>/marstrace.json
   ```

No job yet? In a clone of this repository, `marstrace stats examples/traces/fa4-b300.json` reads the sample above.

## Connect your agent

Claude Code:

```bash
claude plugin marketplace add mars-compute-ai/MarsTrace
claude plugin install marstrace@marscompute
```

Any other MCP client:

```json
{
  "mcpServers": {
    "marstrace": {"command": "marstrace", "args": ["mcp"], "env": {"MARSTRACE_API_KEY": "mt_live_..."}}
  }
}
```

## CLI

```bash
marstrace estimate my-job                  # price a job directory (cubin + marstrace.toml)
marstrace submit my-job --wait             # submit, wait, fetch into marstrace-results/<job>/
marstrace timeline <result> --svg out.svg  # draw a CTA; --by role, --block, --from/--to, --zoom
marstrace bubbles <result>                 # waits and gaps by role, location, iteration
marstrace stats <result>                   # region and role statistics, overlap, slowest
marstrace compare before.json after.json   # what changed between two traces
```

## Docs

[CLI](docs/cli.md), [MCP](docs/mcp.md), [account, modes and billing](docs/account.md), [protocol](docs/protocol.md), [skills](marstrace/skills/), [examples](examples/). Questions and bugs: [issues](https://github.com/mars-compute-ai/MarsTrace/issues).

## License

Source-available under [PolyForm Noncommercial 1.0.0](LICENSE). MarsCompute customers may also use it commercially to access MarsTrace ([details](LICENSE-ADDITIONAL-PERMISSION)).
