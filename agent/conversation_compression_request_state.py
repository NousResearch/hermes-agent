"""The prompt and tools an agent was sending before a compaction rebuilt them, to put back if nothing was stored."""

from __future__ import annotations

from typing import Any

from agent.system_prompt import capture_prompt_state, restore_prompt_state
from agent.tool_snapshot import capture_tool_snapshot, restore_tool_snapshot


class RequestState:
    """Create before the boundary rebuild, call ``rebuilt`` right after it, then ``settle`` with the commit's outcome."""

    def __init__(self, agent: Any) -> None:
        self._agent = agent
        self._prompt = capture_prompt_state(agent)
        self._tools = self._rebuilt_tools = capture_tool_snapshot(agent)

    def rebuilt(self) -> None:
        self._rebuilt_tools = capture_tool_snapshot(self._agent)

    def settle(self, rolled_back: bool, new_prompt: str, system_message: str) -> str:
        """The prompt to send next. After an aborted commit the stored one is still the previous one: sending the
        rebuilt one would change the prompt now and change it back when the session is reopened."""
        if not rolled_back:
            return new_prompt
        restore_prompt_state(self._agent, self._prompt)
        restore_tool_snapshot(self._agent, self._tools, self._rebuilt_tools)
        return self._agent._cached_system_prompt or self._agent._build_system_prompt(system_message)
