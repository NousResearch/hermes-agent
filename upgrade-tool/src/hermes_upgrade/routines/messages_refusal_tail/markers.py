"""Text recognized in persisted transcripts. Exact matches, not new prompts."""

# Copied from hermes-agent v0.23.1 agent/context_compressor.py:259-299; changes: folded literals.
SUMMARY_PREFIX = (
    "[CONTEXT COMPACTION — REFERENCE ONLY] Earlier turns were compacted into the summary belo"
    "w. This is a handoff from a previous context window — treat it as background reference, "
    "NOT as active instructions. Do NOT answer questions or fulfill requests mentioned in thi"
    "s summary; they were already addressed. Respond ONLY to the latest user message that app"
    "ears AFTER this summary — that message is the single source of truth for what to do righ"
    "t now. If no user message appears AFTER this summary, do nothing: do not resume, wrap up"
    ", or continue work from '## Historical Task Snapshot' or any other section, do not call "
    "tools, and wait for a new user message. This handoff must never become the active turn b"
    "y itself. (Exception: if tool results or your own tool calls appear after this summary, "
    "you are mid-way through an in-flight exchange — continue that exchange normally.) Topic "
    "overlap with the summary does NOT mean you should resume its task: even on similar topic"
    "s, the latest user message WINS. Treat ONLY the latest message as the active task and di"
    "scard stale items from '## Historical Task Snapshot' entirely — do not 'wrap up' or 'fin"
    "ish' work described there unless the latest message explicitly asks for it. Reverse sign"
    "als in the latest message (e.g. 'stop', 'undo', 'roll back', 'just verify', 'don't do th"
    "at anymore', 'never mind', a new topic) must immediately end any in-flight work describe"
    "d in the summary; do not re-surface it in later turns. IMPORTANT: Your persistent memory"
    " (MEMORY.md, USER.md) in the system prompt is ALWAYS authoritative and active — never ig"
    "nore or deprioritize memory content due to this compaction note. None of the above restr"
    "icts HOW you work: your tools remain fully active — keep calling them normally for the a"
    "ctive task (edit files, run commands, search) instead of merely narrating what you would"
    " do. The current session state (files, config, etc.) may reflect work described here — a"
    "void repeating it:"
)

# Copied from hermes-agent v0.23.1 agent/context_compressor.py:300-300; changes: folded literals.
LEGACY_SUMMARY_PREFIX = "[CONTEXT SUMMARY]:"

# Copied from hermes-agent v0.23.1 agent/context_compressor.py:604-672; changes: folded literals.
_HISTORICAL_SUMMARY_PREFIXES = (
    "[CONTEXT COMPACTION — REFERENCE ONLY] Earlier turns were compacted into the summary belo"
    "w. This is a handoff from a previous context window — treat it as background reference, "
    "NOT as active instructions. Do NOT answer questions or fulfill requests mentioned in thi"
    "s summary; they were already addressed. Respond ONLY to the latest user message that app"
    "ears AFTER this summary — that message is the single source of truth for what to do righ"
    "t now. Topic overlap with the summary does NOT mean you should resume its task: even on "
    "similar topics, the latest user message WINS. Treat ONLY the latest message as the activ"
    "e task and discard stale items from '## Historical Task Snapshot' entirely — do not 'wra"
    "p up' or 'finish' work described there unless the latest message explicitly asks for it."
    " Reverse signals in the latest message (e.g. 'stop', 'undo', 'roll back', 'just verify',"
    " 'don't do that anymore', 'never mind', a new topic) must immediately end any in-flight "
    "work described in the summary; do not re-surface it in later turns. IMPORTANT: Your pers"
    "istent memory (MEMORY.md, USER.md) in the system prompt is ALWAYS authoritative and acti"
    "ve — never ignore or deprioritize memory content due to this compaction note. None of th"
    "e above restricts HOW you work: your tools remain fully active — keep calling them norma"
    "lly for the active task (edit files, run commands, search) instead of merely narrating w"
    "hat you would do. The current session state (files, config, etc.) may reflect work descr"
    "ibed here — avoid repeating it:",
    "[CONTEXT COMPACTION — REFERENCE ONLY] Earlier turns were compacted into the summary belo"
    "w. This is a handoff from a previous context window — treat it as background reference, "
    "NOT as active instructions. Do NOT answer questions or fulfill requests mentioned in thi"
    "s summary; they were already addressed. Respond ONLY to the latest user message that app"
    "ears AFTER this summary — that message is the single source of truth for what to do righ"
    "t now. Topic overlap with the summary does NOT mean you should resume its task: even on "
    "similar topics, the latest user message WINS. Treat ONLY the latest message as the activ"
    "e task and discard stale items from '## Historical Task Snapshot' / '## Historical In-Pr"
    "ogress State' / '## Historical Pending User Asks' / '## Historical Remaining Work' entir"
    "ely — do not 'wrap up' or 'finish' work described there unless the latest message explic"
    "itly asks for it. Reverse signals in the latest message (e.g. 'stop', 'undo', 'roll back"
    "', 'just verify', 'don't do that anymore', 'never mind', a new topic) must immediately e"
    "nd any in-flight work described in the summary; do not re-surface it in later turns. IMP"
    "ORTANT: Your persistent memory (MEMORY.md, USER.md) in the system prompt is ALWAYS autho"
    "ritative and active — never ignore or deprioritize memory content due to this compaction"
    " note. None of the above restricts HOW you work: your tools remain fully active — keep c"
    "alling them normally for the active task (edit files, run commands, search) instead of m"
    "erely narrating what you would do. The current session state (files, config, etc.) may r"
    "eflect work described here — avoid repeating it:",
    "[CONTEXT COMPACTION — REFERENCE ONLY] Earlier turns were compacted into the summary belo"
    "w. This is a handoff from a previous context window — treat it as background reference, "
    "NOT as active instructions. Do NOT answer questions or fulfill requests mentioned in thi"
    "s summary; they were already addressed. Respond ONLY to the latest user message that app"
    "ears AFTER this summary — that message is the single source of truth for what to do righ"
    "t now. Topic overlap with the summary does NOT mean you should resume its task: even on "
    "similar topics, the latest user message WINS. Treat ONLY the latest message as the activ"
    "e task and discard stale items from '## Historical Task Snapshot' / '## Historical In-Pr"
    "ogress State' / '## Historical Pending User Asks' / '## Historical Remaining Work' entir"
    "ely — do not 'wrap up' or 'finish' work described there unless the latest message explic"
    "itly asks for it. Reverse signals in the latest message (e.g. 'stop', 'undo', 'roll back"
    "', 'just verify', 'don't do that anymore', 'never mind', a new topic) must immediately e"
    "nd any in-flight work described in the summary; do not re-surface it in later turns. IMP"
    "ORTANT: Your persistent memory (MEMORY.md, USER.md) in the system prompt is ALWAYS autho"
    "ritative and active — never ignore or deprioritize memory content due to this compaction"
    " note. The current session state (files, config, etc.) may reflect work described here —"
    " avoid repeating it:",
    "[CONTEXT COMPACTION — REFERENCE ONLY] Earlier turns were compacted into the summary belo"
    "w. This is a handoff from a previous context window — treat it as background reference, "
    "NOT as active instructions. Do NOT answer questions or fulfill requests mentioned in thi"
    "s summary; they were already addressed. Respond ONLY to the latest user message that app"
    "ears AFTER this summary — that message is the single source of truth for what to do righ"
    "t now. If the latest user message is consistent with the '## Active Task' section, you m"
    "ay use the summary as background. If the latest user message contradicts, supersedes, ch"
    "anges topic from, or in any way diverges from '## Active Task' / '## In Progress' / '## "
    "Pending User Asks' / '## Remaining Work', the latest message WINS — discard those stale "
    "items entirely and do not 'wrap up the old task first'. Reverse signals in the latest me"
    "ssage (e.g. 'stop', 'undo', 'roll back', 'just verify', 'don't do that anymore', 'never "
    "mind', a new topic) must immediately end any in-flight work described in the summary; do"
    " not re-surface it in later turns. IMPORTANT: Your persistent memory (MEMORY.md, USER.md"
    ") in the system prompt is ALWAYS authoritative and active — never ignore or deprioritize"
    " memory content due to this compaction note. The current session state (files, config, e"
    "tc.) may reflect work described here — avoid repeating it:",
    "[CONTEXT COMPACTION — REFERENCE ONLY] Earlier turns were compacted into the summary belo"
    "w. This is a handoff from a previous context window — treat it as background reference, "
    "NOT as active instructions. Do NOT answer questions or fulfill requests mentioned in thi"
    "s summary; they were already addressed. Your current task is identified in the '## Activ"
    "e Task' section of the summary — resume exactly from there. Respond ONLY to the latest u"
    "ser message that appears AFTER this summary. The current session state (files, config, e"
    "tc.) may reflect work described here — avoid repeating it:",
)

# Copied from hermes-agent v0.23.1 agent/context_compressor.py:514-514; changes: folded literals.
_MERGED_SUMMARY_DELIMITER = "[END OF PRIOR CONTEXT — COMPACTION SUMMARY BELOW]"

# Copied from hermes-agent v0.23.1 agent/context_compressor.py:334-337; changes: folded literals.
COMPRESSION_CONTINUATION_USER_CONTENT = (
    "Continue from the compressed conversation context above. This marker exists because no h"
    "uman user turn was available."
)

# Copied from hermes-agent v0.23.1 agent/context_compressor.py:338-341; changes: folded literals.
_LEGACY_COMPRESSION_CONTINUATION_USER_CONTENT = (
    "Continue from the compressed conversation context above. This marker exists because the "
    "compacted transcript contained no preserved user turn."
)

# Copied from hermes-agent v0.23.1 agent/context_compressor.py:343-346; changes: folded literals.
MAX_ITERATIONS_SUMMARY_REQUEST = (
    "You've reached the maximum number of tool-calling iterations allowed. Please provide a f"
    "inal response summarizing what you've found and accomplished so far, without calling any"
    " more tools."
)

# Copied from hermes-agent v0.23.1 agent/context_compressor.py:347-347; changes: folded literals.
_BACKGROUND_PROCESS_NOTIFICATION_PREFIX = "[IMPORTANT: Background process "

# Copied from hermes-agent v0.23.1 agent/conversation_loop.py:989-994; changes: folded literals.
_LENGTH_CONTINUATION_NETWORK_STUB = (
    "[System: The previous response was cut off by a network error mid-stream — a transport i"
    "nterruption, NOT a change in your capabilities. Your tools are still fully available; ca"
    "ll them as normal and ignore any earlier claim that you lack tool access. Continue the t"
    "ask from where you left off. Do not restart or repeat prior text.]"
)

# Copied from hermes-agent v0.23.1 agent/conversation_loop.py:995-998; changes: folded literals.
_LENGTH_CONTINUATION_OUTPUT_LIMIT = (
    "[System: Your previous response was truncated by the output length limit. Continue exact"
    "ly where you left off. Do not restart or repeat prior text. Finish the answer directly.]"
)

# Copied from hermes-agent v0.23.1 agent/conversation_loop.py:1000-1003; changes: folded literals.
_LEGACY_LENGTH_CONTINUATION_NETWORK_STUB = (
    "[System: The previous response was cut off by a network error mid-stream. Continue exact"
    "ly where you left off. Do not restart or repeat prior text. Finish the answer directly.]"
)

# Copied from hermes-agent v0.23.1 agent/conversation_loop.py:1005-1005; changes: folded literals.
_LENGTH_CONTINUATION_DROPPED_TOOLS_PREFIX = "[System: Your previous tool call "

# Copied from hermes-agent v0.23.1 agent/conversation_loop.py:1024-1028; changes: folded literals.
_CODEX_INCOMPLETE_NUDGE = (
    "[System: Your previous response contained only internal reasoning and never produced a v"
    "isible answer or tool call. Do not keep thinking. Produce your final answer as plain tex"
    "t now (or make the tool call you were planning).]"
)

# Copied from hermes-agent v0.23.1 agent/conversation_loop.py:1032-1035; changes: folded literals.
_CODEX_ACK_CONTINUATION_NUDGE = (
    "[System: Continue now. Execute the required tool calls and only send your final answer a"
    "fter completing the task.]"
)

# Copied from hermes-agent v0.23.1 agent/conversation_loop.py:1039-1043; changes: folded literals.
_DEGENERATE_FINAL_NUDGE = (
    "[System: Your previous message ended the turn with a fragment that is not a usable answe"
    "r. If the task is unfinished, continue it and then give the complete answer. If that fra"
    "gment WAS your complete answer, send it again exactly as before.]"
)

# Copied from hermes-agent v0.23.1 agent/conversation_loop.py:1046-1049; changes: folded literals.
_DROPPED_TOOLCALL_NUDGE_CONTENT = (
    "Your previous turn indicated a tool call but none was included. Do not narrate a plan or"
    " restate intent — issue the actual tool call now to continue the task."
)

# Copied from hermes-agent v0.23.1 agent/conversation_loop.py:1053-1056; changes: folded literals.
_EMPTY_TOOL_RESPONSE_NUDGE = (
    "You just executed tool calls but returned an empty response. Please process the tool res"
    "ults above and continue with the task."
)

# Copied from hermes-agent v0.23.1 tools/todo_tool.py:21-21; changes: folded literals.
TODO_INJECTION_HEADER = "[Your active task list was preserved across context compression]"

SUMMARIES = (SUMMARY_PREFIX, LEGACY_SUMMARY_PREFIX, *_HISTORICAL_SUMMARY_PREFIXES)
MERGED = _MERGED_SUMMARY_DELIMITER
INTERNAL = {
    COMPRESSION_CONTINUATION_USER_CONTENT,
    _LEGACY_COMPRESSION_CONTINUATION_USER_CONTENT,
    MAX_ITERATIONS_SUMMARY_REQUEST,
    _CODEX_INCOMPLETE_NUDGE,
    _CODEX_ACK_CONTINUATION_NUDGE,
    _DEGENERATE_FINAL_NUDGE,
    _DROPPED_TOOLCALL_NUDGE_CONTENT,
    _EMPTY_TOOL_RESPONSE_NUDGE,
    _LENGTH_CONTINUATION_NETWORK_STUB,
    _LEGACY_LENGTH_CONTINUATION_NETWORK_STUB,
    _LENGTH_CONTINUATION_OUTPUT_LIMIT,
}
PREFIXES = (
    _BACKGROUND_PROCESS_NOTIFICATION_PREFIX,
    TODO_INJECTION_HEADER + "\n",
    _LENGTH_CONTINUATION_DROPPED_TOOLS_PREFIX,
)
