from importlib import resources
from marstrace.error import MarsTraceError


class AgentGuide:
    """The skills that teach an agent to use MarsTrace, as the package ships them.

    An agent that has the Claude Code plugin loads them as skills; any other agent reads them
    through ``marstrace guide`` or the MCP tool ``marstrace_guide``.
    """

    # topic -> the skill and the file of it that covers the topic
    MAP_TOPIC_SKILL = {
        "submit": ("marstrace-submit", "SKILL.md"),
        "timeline": ("marstrace-timeline", "SKILL.md"),
        "bubbles": ("marstrace-bubbles", "SKILL.md"),
        "stats": ("marstrace-stats", "SKILL.md"),
        "remote": ("marstrace-submit", "reference.md"),
        "read": ("marstrace-timeline", "reference.md"),
    }
    MAP_TOPIC_SUMMARY = {
        "submit": "submit a kernel: GPU, cubin, marstrace.toml, record budget, estimate, fetch",
        "timeline": "draw a trace as a timeline per warp or role, in the terminal or as SVG/PNG",
        "bubbles": "find where warps wait or have gaps, by role, location and iteration",
        "stats": "region and role statistics, overlap, and comparing two traces",
        "remote": "set up an account and a key, gather a workspace, estimate, submit and fetch a job (full reference)",
        "read": "gate a fetched trace and read it with marstrace show (full reference)",
    }
    FRONTMATTER_FENCE = "---"

    CONSOLE_URL = "https://console.marscompute.ai"
    # the steps that give a user a MarsTrace key with credit behind it, as the console orders them
    SETUP_STEPS = (
        "MarsTrace needs a MarsCompute account with credit and a MarsTrace API key. Registration "
        "needs no approval. Walk the user through it; never ask them to paste the key into the chat:\n"
        f"1. Register at {CONSOLE_URL}/register with an email code or Google; the workspace is active at once.\n"
        f"2. Save the billing profile at {CONSOLE_URL}/tenant/billing/profile, which accepts the Terms.\n"
        f"3. Add credit at {CONSOLE_URL}/tenant/billing/credits; a job starts only while the "
        "balance reaches the minimum that marstrace credit shows ($100 for a fast job).\n"
        f"4. Create a key at {CONSOLE_URL}/tenant/api-keys, choosing MarsTrace under Models. "
        "It starts with mt_live_; the console's other API keys do not work here.\n"
        "5. The user sets it in the shell that starts the agent, e.g. "
        "export MARSTRACE_API_KEY=mt_live_..., then restarts the agent so the MCP server reads it.\n"
        "Without a key, marstrace hardware lists the GPUs and marstrace check checks a job directory.\n"
        "Read the workflow with marstrace guide submit (MCP: marstrace_guide, topic submit)."
    )

    @classmethod
    def topics(cls) -> list[str]:
        """The topics a guide can be read on.

        Returns:
            the topic names, in the order an agent needs them
        """
        return list(cls.MAP_TOPIC_SKILL)

    @classmethod
    def text(cls, topic: str) -> str:
        """The guide on one topic: its skill without the skill's front matter.

        Args:
            topic: a name from ``topics()``

        Returns:
            the guide, as Markdown

        Raises:
            MarsTraceError: the topic is not one the package has a guide on
        """
        found = cls.MAP_TOPIC_SKILL.get(topic)
        if found is None:
            raise MarsTraceError(
                f"no guide on {topic!r}; the topics are {', '.join(cls.topics())}"
            )
        skill, file_name = found
        text = (
            resources.files("marstrace")
            .joinpath("skills", skill, file_name)
            .read_text(encoding="utf-8")
        )
        if text.startswith(cls.FRONTMATTER_FENCE):
            end = text.find(
                "\n" + cls.FRONTMATTER_FENCE,
                len(cls.FRONTMATTER_FENCE),
            )
            if end >= 0:
                text = text[end + len(cls.FRONTMATTER_FENCE) + 1 :]
        return text.lstrip("\n")
