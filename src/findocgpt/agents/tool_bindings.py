"""Enforced tool binding registry. DESIGN.md §10.1.

Reads allowed-tool table from configs/agents.yaml under the `agents:` key,
each entry shaped {agent_name: {tools: [...]}}. get_tools_for_agent()
returns ONLY that agent's bound tools.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import yaml

_CONFIG_PATH = Path("configs/agents.yaml")

_TOOL_REGISTRY: dict[str, Callable] = {}


def register_tool(name: str):
    def deco(fn: Callable) -> Callable:
        _TOOL_REGISTRY[name] = fn
        return fn
    return deco


class ToolBindingError(RuntimeError):
    """Raised if config references a tool not registered, or an agent not in config."""


def _load_binding_table() -> dict[str, list[str]]:
    if not _CONFIG_PATH.exists():
        raise ToolBindingError(f"{_CONFIG_PATH} missing — bindings must be config-driven, no fallback")
    with open(_CONFIG_PATH) as f:
        cfg = yaml.safe_load(f)
    agents_block = cfg.get("agents")
    if not agents_block:
        raise ToolBindingError("configs/agents.yaml has no 'agents' section")

    table: dict[str, list[str]] = {}
    for agent_name, agent_cfg in agents_block.items():
        if not isinstance(agent_cfg, dict) or "tools" not in agent_cfg:
            raise ToolBindingError(
                f"agents.{agent_name} in configs/agents.yaml missing a 'tools' list"
            )
        table[agent_name] = agent_cfg["tools"] or []
    return table


def get_tools_for_agent(agent_name: str) -> list[Callable]:
    table = _load_binding_table()
    if agent_name not in table:
        raise ToolBindingError(f"agent '{agent_name}' not declared in configs/agents.yaml")

    tools = []
    for tool_name in table[agent_name]:
        if tool_name not in _TOOL_REGISTRY:
            raise ToolBindingError(
                f"'{tool_name}' bound to '{agent_name}' in config but never registered "
                f"via @register_tool — fix the typo or register it"
            )
        tools.append(_TOOL_REGISTRY[tool_name])
    return tools


def assert_no_extra_tools(agent_name: str, tools_actually_bound: list[Callable]) -> None:
    allowed = {t.__name__ for t in get_tools_for_agent(agent_name)}
    actual = {t.__name__ for t in tools_actually_bound}
    extra = actual - allowed
    if extra:
        raise ToolBindingError(f"agent '{agent_name}' bound extra tools not in config: {extra}")