// The gateway sends the result as the tool's own JSON text (gateway/session_tool_events.py::bounded_result).
const parsed = (value: unknown): unknown => {
  if (typeof value !== 'string' || !value.startsWith('{')) {
    return value
  }

  try {
    return JSON.parse(value)
  } catch {
    return null
  }
}

const asRecord = (raw: unknown): Record<string, unknown> => {
  const value = parsed(raw)

  return value && typeof value === 'object' && !Array.isArray(value) ? (value as Record<string, unknown>) : {}
}

const text = (value: unknown): string => (typeof value === 'string' ? value.trim() : '')

/**
 * The trail note for a call an approval gate or command guard refused, so it never ran (a denied
 * or timed-out approval, a hardline block, a supervised gateway's lifecycle guard), else ''.
 * terminal marks approval refusals `status: "blocked"`; the error opens with `BLOCKED` (approval)
 * or `Blocked:` (lifecycle and workdir guards); a human decision also carries the one-line
 * `user_summary` (tools/approval.py::_denied), which is what the user should read.
 */
export const toolRefusalNote = (result: unknown): string => {
  const record = asRecord(result)
  const summary = text(record.user_summary)
  const error = text(record.error)

  if (!summary && record.status !== 'blocked' && !/^(?:BLOCKED\b|Blocked:)/.test(error)) {
    return ''
  }

  return summary || error.split('\n', 1)[0] || 'blocked'
}
