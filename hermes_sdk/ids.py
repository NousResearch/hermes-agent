"""Distinct identifiers carried by hook snapshots."""

from typing import NewType

ApiRequestId = NewType("ApiRequestId", str)
"""Identifies one model request within a turn."""
ConversationId = NewType("ConversationId", str)
"""The conversation's first session ID. It survives compaction and is shared with delegated children."""
MemberId = NewType("MemberId", str)
"""Identifies one member of a Group Chat room."""
PluginId = NewType("PluginId", str)
"""Identifies an installed plugin."""
RequestId = NewType("RequestId", str)
"""Pairs an approval or input request with its outcome."""
RoomId = NewType("RoomId", str)
"""Identifies a Group Chat room."""
SenderId = NewType("SenderId", str)
"""Identifies the user who sent the message, as the platform reports it."""
SessionId = NewType("SessionId", str)
"""Identifies one stored session. Compaction can replace it."""
SessionKey = NewType("SessionKey", str)
"""Identifies the chat or client a session is routed to."""
SubagentId = NewType("SubagentId", str)
"""Identifies one delegated child agent."""
TaskId = NewType("TaskId", str)
"""Identifies a unit of work: a tool's task, a room task or a Kanban task."""
ThreadId = NewType("ThreadId", str)
"""Identifies a thread within a Group Chat room."""
ToolCallId = NewType("ToolCallId", str)
"""Identifies one tool call from the model."""
TurnId = NewType("TurnId", str)
"""Identifies one turn within a session."""
