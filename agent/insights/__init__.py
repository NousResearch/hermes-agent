"""``hermes insights``: usage reports from the session database.

``report``: the queries, the report and its text form. ``tool_context``: which tool descriptions every request
carries although few sessions use them.
"""

from agent.insights.report import InsightsEngine

__all__ = ["InsightsEngine"]
