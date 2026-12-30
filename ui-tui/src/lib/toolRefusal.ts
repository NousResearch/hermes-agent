// The gateway sends the result as the tool's own JSON text (gateway/session_tool_events.py::bounded_result).
const parsed = (value: unknown): unknown => {
  if (typeof value !== 'string' || !value.startsWith('{')) {
    return value
  }

  // From the second identical failure on, advice for the agent follows the JSON line
  // (agent/tool_guardrails.py::append_tool_result_note).
  for (const json of [value, value.split('\n', 1)[0]!]) {
    try {
      return JSON.parse(json)
    } catch {
      // Not the whole text: try its first line.
    }
  }

  return null
}

const asRecord = (raw: unknown): Record<string, unknown> => {
  const value = parsed(raw)

  return value && typeof value === 'object' && !Array.isArray(value) ? (value as Record<string, unknown>) : {}
}

const text = (value: unknown): string => (typeof value === 'string' ? value.trim() : '')

/**
 * The trail note for a call an approval gate or command guard refused, so it never ran (a denied
 * or timed-out approval, a hardline block, a supervised gateway's lifecycle guard), else ''.
 * terminal marks approval refusals `status: "blocked"` and a missing workdir `executed: false`; the error opens with `BLOCKED` (approval)
 * or `Blocked:` (lifecycle and workdir guards); a human decision also carries the one-line
 * `user_summary` (tools/approval.py::_denied), which is what the user should read.
 */
export const toolRefusalNote = (toolName: string | undefined, result: unknown): string => {
  // Elsewhere `status: "blocked"` can be a success, such as a Kanban task the agent blocked.
  if (toolName !== 'terminal' && toolName !== 'execute_code') {
    return ''
  }

  const record = asRecord(result)
  const summary = text(record.user_summary)
  const error = text(record.error)

  const refused = record.status === 'blocked' || record.executed === false || /^(?:BLOCKED\b|Blocked:)/.test(error)

  if (!summary && !refused) {
    return ''
  }

  return summary || error.split('\n', 1)[0] || 'blocked'
}
