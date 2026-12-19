"""Distinct identifiers carried by hook snapshots."""

from typing import NewType

ApiRequestId = NewType("ApiRequestId", str)
ConversationId = NewType("ConversationId", str)
MemberId = NewType("MemberId", str)
PluginId = NewType("PluginId", str)
RequestId = NewType("RequestId", str)
RoomId = NewType("RoomId", str)
SenderId = NewType("SenderId", str)
SessionId = NewType("SessionId", str)
SessionKey = NewType("SessionKey", str)
SubagentId = NewType("SubagentId", str)
TaskId = NewType("TaskId", str)
ThreadId = NewType("ThreadId", str)
ToolCallId = NewType("ToolCallId", str)
TurnId = NewType("TurnId", str)
