"""The closing summary a turn asks for when it runs out of iterations.

- ``provider_call``: sends one summary attempt through the plugins' execution middleware and Relay.
"""

from agent.iteration_summary.provider_call import managed_summary_call

__all__ = ["managed_summary_call"]
