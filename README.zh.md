# MarsTrace

在云上的 H200、B200、B300 上，从你的编码 agent 里看清 CUDA kernel 内部每个 warp 在做什么。

[English](README.md)

![FlashAttention-4 前向在 B300 上：一个 CTA 内各 warp 角色的时间线](docs/images/fa4-b300-timeline.svg)

*一份真实的 MarsTrace 结果：FlashAttention-4 跑在 B300 上。每个 warp 角色依次处理 16 个 tile；放大的部分能看到各角色先后从 tile #0 交接到 #1，tile 之间留有小的空隙。图由 `marstrace timeline` 画出。*

## 功能

- **kernel 内部的 trace**：agent 提交 cubin 和一句需求，云上 GPU 那边的 agent 埋点、运行，返回每个 warp 的时间线。本地不需要 GPU。
- **画出来**：`marstrace timeline` 在终端里画，也能导出 SVG/PNG。
- **找 bubble**：`marstrace bubbles` 按角色、位置、迭代汇总空等和空隙。
- **看数据**：`marstrace stats` 给出各段耗时分布、迭代时长、角色重叠比例；`marstrace compare` 对比两次 trace。
- **为 agent 设计**：MCP server，每条命令都有 `--json`，配套 skills 教 agent 怎么用。

## 快速开始

1. 在 [console.marscompute.ai](https://console.marscompute.ai/register) 拿一个 MarsTrace key（`mt_live_...`，[步骤](docs/account.md)）。MarsTrace 目前是早期访问：workspace 开通后 job 才会运行。
2. 安装并设置 key：
   ```bash
   pip install 'git+https://github.com/mars-compute-ai/MarsTrace@v0.3.3'
   export MARSTRACE_API_KEY=mt_live_...
   ```
3. 接入 agent（见下），然后直接说，例如：*"在 B300 上 trace `src/attn.py` 里的 `flash_fwd`，seqlen 8192，告诉我每个 warp 角色在哪里等。"*
4. 看结果：
   ```bash
   marstrace timeline marstrace-results/<job>/marstrace.json --by role
   marstrace bubbles  marstrace-results/<job>/marstrace.json
   ```

还没有 job？在本仓库的 clone 里运行 `marstrace stats examples/traces/fa4-b300.json`，读的就是上面那份样本。

## 接入 agent

Claude Code：

```bash
claude plugin marketplace add mars-compute-ai/MarsTrace
claude plugin install marstrace@marscompute
```

其他 MCP 客户端：

```json
{
  "mcpServers": {
    "marstrace": {"command": "marstrace", "args": ["mcp"], "env": {"MARSTRACE_API_KEY": "mt_live_..."}}
  }
}
```

## CLI

```bash
marstrace estimate my-job                  # 给一个 job 目录（cubin + marstrace.toml）报价
marstrace submit my-job --wait             # 提交、等待、取回到 marstrace-results/<job>/
marstrace timeline <result> --svg out.svg  # 画一个 CTA；--by role、--block、--from/--to、--zoom
marstrace bubbles <result>                 # 按角色、位置、迭代列出空等和空隙
marstrace stats <result>                   # 各段和各角色的统计、重叠、最慢的区间
marstrace compare before.json after.json   # 两次 trace 之间变了什么
```

## 文档

[CLI](docs/cli.md)、[MCP](docs/mcp.md)、[账户、模式和计费](docs/account.md)、[协议](docs/protocol.md)、[skills](marstrace/skills/)、[示例](examples/)。问题和 bug：[issues](https://github.com/mars-compute-ai/MarsTrace/issues)。

## 许可证

源码以 [PolyForm Noncommercial 1.0.0](LICENSE) 公开。MarsCompute 的客户还可以为访问 MarsTrace 而商用（[详情](LICENSE-ADDITIONAL-PERMISSION)）。
