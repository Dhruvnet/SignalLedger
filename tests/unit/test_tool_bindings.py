"""Tests against the REAL configs/agents.yaml on disk -- not mocked, since
this file's whole job is to prove the config is loadable and correctly
enforced. Run from repo root (same as other tests, given configfile in
pyproject.toml).
"""
from __future__ import annotations

import pytest

from findocgpt.agents import tool_bindings
from findocgpt.agents.tool_bindings import (
    ToolBindingError,
    get_tools_for_agent,
    register_tool,
)


def test_drift_agent_bindings_load_from_real_config():
    # drift_agent.py's @register_tool decorators run on import -- import it
    # here so the registry is populated before we ask for its tools.
    import findocgpt.agents.drift_agent  # noqa: F401

    tools = get_tools_for_agent("drift_agent")
    names = {t.__name__ for t in tools}

    assert names == {"get_evidence_pack", "get_prior_year_filing"}


def test_supervisor_has_zero_bound_tools():
    assert get_tools_for_agent("supervisor") == []


def test_unknown_agent_raises():
    with pytest.raises(ToolBindingError, match="not declared"):
        get_tools_for_agent("some_agent_not_in_config")


def test_config_referencing_unregistered_tool_raises(monkeypatch):
    # simulate a config typo: bind an agent to a tool name that was never
    # @register_tool'd anywhere
    monkeypatch.setattr(
        tool_bindings, "_load_binding_table",
        lambda: {"drift_agent": ["get_evidence_pack", "totally_made_up_tool"]},
    )
    with pytest.raises(ToolBindingError, match="never registered"):
        get_tools_for_agent("drift_agent")


def test_missing_config_file_raises(monkeypatch, tmp_path):
    fake_path = tmp_path / "does_not_exist.yaml"
    monkeypatch.setattr(tool_bindings, "_CONFIG_PATH", fake_path)
    with pytest.raises(ToolBindingError, match="missing"):
        get_tools_for_agent("drift_agent")


def test_assert_no_extra_tools_catches_accidental_extra_bind():
    import findocgpt.agents.drift_agent  # noqa: F401

    @register_tool("_sneaky_extra_tool_for_test")
    def _sneaky_extra_tool_for_test():
        ...

    real_tools = get_tools_for_agent("drift_agent")
    with pytest.raises(ToolBindingError, match="extra tools"):
        tool_bindings.assert_no_extra_tools("drift_agent", real_tools + [_sneaky_extra_tool_for_test])