"""Swarms: agents started by code instead of by a chat turn.

``runtime.run_agent`` is the engine: one blocking agent run, usable from any Hermes process. A swarm script
(``hermes swarm run FILE``) imports its three functions from here::

    from agent.swarm import agent, map_items, parallel
"""

from agent.swarm.runtime import AgentRun, run_agent
from agent.swarm.script import agent, map_items, parallel

__all__ = ["AgentRun", "agent", "map_items", "parallel", "run_agent"]
