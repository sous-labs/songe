"""Providers and the short list of cloud models Songe suggests.

Update CURATED per release from OpenRouter's public model list
(GET https://openrouter.ai/api/v1/models, no key needed): strong frontier
models only, one marked recommended. Any other model id can be typed in.
Last checked 2026-11-25.
"""

OPENROUTER_URL = "https://openrouter.ai/api/v1"
# Coding-agent CLIs run with the user's own login (cloud/agents.py): the one
# place their names, commands, login hints and default nightly calls live.
# Codex's default is lower: even cut down (agents.LEAN) each call sends
# several thousand tokens of its own (live, 2026-11-30: 4.6k for a one-word
# question, 22.4k before), against about 1k for Claude Code. 20 still covers
# a Dream: the judge asks up to 12 answers a call (sleep/judged.BATCH), so
# 24 moments at two strengths take about 8 calls, beside one SFD call per
# kept practice scene.
AGENTS = {
    "claude-code": {"label": "Claude Code", "command": "claude", "login": "run `claude` then /login", "calls": 200},
    "codex": {"label": "Codex", "command": "codex", "login": "run `codex login`", "calls": 20},
}
AGENT_PROVIDERS = tuple(AGENTS)
# API providers, then the agent CLIs.
PROVIDERS = ("openrouter", "custom", *AGENT_PROVIDERS)

# (model id, label). The first one is the recommended default.
CURATED = (
    ("anthropic/claude-sonnet-5.5", "Claude Sonnet 5.5 · recommended"),
    ("anthropic/claude-opus-5.5", "Claude Opus 5.5 · strongest, costs more"),
    ("openai/gpt-6.2-sol", "GPT-6.2 Sol"),
    ("google/gemini-4-carbon", "Gemini 4 Carbon"),
    ("deepseek/deepseek-v4-pro-0813", "DeepSeek V4 Pro · low cost"),
    ("moonshotai/kimi-k3.1-pro", "Kimi K3.1 Pro · low cost"),
)
RECOMMENDED = CURATED[0][0]

# List prices, USD per token, from the same list (checked 2026-11-30): what
# the budget counts when the endpoint reports no cost (a custom endpoint,
# e.g. OpenAI's own API, whose model list has no prices). Matched on the
# model id without its vendor prefix, so "gpt-6.2-sol" finds openai/gpt-6.2-sol.
LIST_PRICES = {
    "anthropic/claude-sonnet-5.5": (2e-6, 1e-5),
    "anthropic/claude-opus-5.5": (4e-6, 2e-5),
    "openai/gpt-6.2-sol": (2e-6, 1e-5),
    "openai/gpt-6.2-astra": (8e-6, 4e-5),
    "google/gemini-4-carbon": (2e-6, 1e-5),
    "deepseek/deepseek-v4-pro-0813": (1e-7, 5e-6),
    "moonshotai/kimi-k3.1-pro": (2.53e-7, 8.8e-6),
}
# Any other model with no prices: a cautious estimate, above every listed
# frontier model's price, so the nightly budget still binds (spending comes
# in under it, never over).
ESTIMATE = {"prompt": 1e-5, "completion": 5e-5}


def list_price(model: str) -> dict:
    """A model's list price as {prompt, completion} per token, or {}."""
    bare = (model or "").strip().lower().rsplit("/", 1)[-1].split(":", 1)[0]
    for name, (prompt, completion) in LIST_PRICES.items():
        if name.rsplit("/", 1)[-1] == bare:
            return {"prompt": prompt, "completion": completion}
    return {}

# Where each provider's terms live; the user decides whether they fit.
TERMS = {
    "openrouter": "https://openrouter.ai/terms",
}


def base_url(provider: str, custom: str = "") -> str:
    if provider in AGENT_PROVIDERS:
        return ""
    return OPENROUTER_URL if provider == "openrouter" else custom.rstrip("/")


def provider_label(provider: str, url: str = "") -> str:
    if provider == "openrouter":
        return "OpenRouter"
    if provider in AGENTS:
        return AGENTS[provider]["label"]
    from urllib.parse import urlparse

    return urlparse(url).hostname or "custom endpoint"
