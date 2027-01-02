import { clipUnits } from '@hermes/shared/text-clip'

import { summarizeShellCommand } from '@/lib/summarize-command'
import { extractToolErrorMessage } from '@/lib/tool-result-summary'

export function isRecord(value: unknown): value is Record<string, unknown> {
  return Boolean(value && typeof value === 'object' && !Array.isArray(value))
}

/**
 * User-friendly step label from browser_exec code's leading `# …` comment.
 * Mirrors agent/display.py:_browser_exec_step_label (CLI/TUI) so every
 * surface derives the same label from the same convention.
 */
export function browserExecStepLabel(code: string, maxChars = 80): null | string {
  const first = code.trim().split('\n', 1)[0]?.trim() ?? ''

  if (!first.startsWith('#')) {
    return null
  }

  const label = first.replace(/^#+/, '').trim()

  if (!label) {
    return null
  }

  return label.length > maxChars ? `${clipUnits(label, maxChars - 1)}…` : label
}

export function compactPreview(value: unknown, max = 72): string {
  let raw: unknown

  if (typeof value === 'string') {
    raw = value
  } else {
    raw = parseMaybeObject(value).context
  }

  if (typeof raw !== 'string') {
    if (raw == null) {
      raw = ''
    } else {
      try {
        raw = JSON.stringify(raw)
      } catch {
        raw = String(raw)
      }
    }
  }

  const line = (raw as string).replace(/\s+/g, ' ').trim()

  return line.length > max ? `${clipUnits(line, max - 1)}…` : line
}

// Python line breaks and comparisons aren't shell separators or redirects.
// Scan just the preamble for a step comment or the first useful statement.
export function commandLabel(toolName: string, code: string): string {
  if (toolName !== 'execute_code') {
    return summarizeShellCommand(code)
  }

  let inParens = false
  let continued = false
  let fallback = ''

  for (const raw of code.split('\n', 32)) {
    const line = raw.trim()

    if (!line || /^#(?:!|.*\bcoding[:=])/.test(line)) {
      continue
    }

    if (inParens || continued || /^(?:from|import)\s/.test(line)) {
      const statement = line.split('#', 1)[0]!.trimEnd()
      const separator = statement.indexOf(';')
      const inline = separator < 0 ? '' : line.slice(separator + 1).trim()

      if (inline) {
        return compactPreview(inline, 56)
      }

      fallback ||= line
      inParens = (inParens || statement.includes('(')) && !statement.includes(')')
      continued = statement.endsWith('\\')
      continue
    }

    // Prefer the loop or call that uses a collection over its initializer.
    if (/^\w+\s*=\s*(?:\[.*\]|\{.*\})$/.test(line)) {
      fallback = line
      continue
    }

    const label = line.replace(/^#+\s*/, '')

    if (label) {
      return compactPreview(label, 56)
    }
  }

  return compactPreview(fallback || code, 56)
}

export function contextValue(value: unknown): string {
  const row = parseMaybeObject(value)

  if (typeof row.context === 'string') {
    return row.context
  }

  if (typeof row.preview === 'string') {
    return row.preview
  }

  return typeof value === 'string' ? value : ''
}

// Each tool result is server-capped (~100KB), but a turn over a big directory
// stacks many rows; painting/serializing them all floods the renderer (freeze,
// then OOM). Clamp every inline-painted payload to a bounded slice — the row's
// Copy button still reads the uncapped `view.detail` for the full output.
export const MAX_TOOL_RENDER_CHARS = 20_000

export function clampForDisplay(value: string, max = MAX_TOOL_RENDER_CHARS): string {
  if (value.length <= max) {
    return value
  }

  const omitted = value.length - max

  return `${clipUnits(value, max)}\n\n… ${omitted.toLocaleString()} more characters truncated — use Copy for the full output.`
}

export function prettyJson(value: unknown): string {
  const raw = typeof value === 'string' ? value : JSON.stringify(value, null, 2)

  return clampForDisplay(raw ?? '')
}

export function parseMaybeObject(value: unknown): Record<string, unknown> {
  if (isRecord(value)) {
    return value
  }

  if (typeof value !== 'string' || !value.trim()) {
    return {}
  }

  try {
    const parsed = JSON.parse(value)

    return isRecord(parsed) ? parsed : {}
  } catch {
    return {}
  }
}

/** Tools whose refused calls are the agent's own retry loop (a skill write
 *  refused by the size cap or a stale old_string), not something the user must
 *  act on — except a batch whose rollback failed, which left partial changes.
 *  Mirrors agent/display.py::is_neutral_failure. */
const NEUTRAL_FAILURE_TOOLS: ReadonlySet<string> = new Set(['skill_manage'])

export function isNeutralFailure(toolName: string | undefined, result: unknown): boolean {
  if (!NEUTRAL_FAILURE_TOOLS.has(toolName ?? '')) {
    return false
  }

  // Only the error text: a refused patch also returns a file_preview of the
  // skill, whose own prose may mention the marker.
  const error = parseMaybeObject(result).error ?? (typeof result === 'string' ? result : '')

  return !String(error).includes('ROLLBACK FAILED')
}

/** A job the user left out on a batched schedule card (`declined: true`), alone or as every failing
 *  call of a tool_call batch: an answer, not a failure. */
export function isLeftOut(result: unknown): boolean {
  const record = parseMaybeObject(result)

  if (record.declined === true) {
    return true
  }

  const failed = (Array.isArray(record.results) ? record.results : [])
    .map(parseMaybeObject)
    .filter(inner => inner.success === false || Boolean(inner.error))

  return failed.length > 0 && failed.every(inner => inner.declined === true)
}

/** Tools whose refused call reads "Blocked" instead of "Ran" (the only rows
 *  and summary clause that carry that verb). Elsewhere a refusal stays an
 *  ordinary failure: a browser URL-policy "Blocked: …" is still a failed call. */
const REFUSABLE_COMMAND_TOOLS: ReadonlySet<string> = new Set(['execute_code', 'terminal'])

/** A command's result fields. From the second identical failure on, the agent
 *  appends advice in a paragraph after the JSON line
 *  (agent/tool_guardrails.py::append_tool_result_note). */
function refusedCommandResult(result: unknown): Record<string, unknown> {
  const whole = parseMaybeObject(result)

  return typeof result === 'string' && !Object.keys(whole).length ? parseMaybeObject(result.split('\n', 1)[0]) : whole
}

/** A command an approval gate or command guard refused, so it never ran: a
 *  denied, timed-out or undeliverable approval, a hardline/deny-rule block, a
 *  supervised gateway's lifecycle guard. terminal marks approval refusals
 *  `status: "blocked"` and a missing workdir `executed: false`; both tools open
 *  the error with `BLOCKED` (approval) or `Blocked:` (lifecycle and workdir
 *  guards); a human decision also carries `user_summary`
 *  (tools/approval.py::_denied). */
export function toolCallBlocked(part: { result?: unknown; toolName?: string }): boolean {
  if (!REFUSABLE_COMMAND_TOOLS.has(part.toolName ?? '')) {
    return false
  }

  const result = refusedCommandResult(part.result)

  return (
    result.status === 'blocked' ||
    result.executed === false ||
    (typeof result.user_summary === 'string' && Boolean(result.user_summary.trim())) ||
    (typeof result.error === 'string' && /^(?:BLOCKED\b|Blocked:)/.test(result.error.trim()))
  )
}

/** A refused call with its result as fields, without any advice that follows them. */
export function withRefusalFields<T extends { result?: unknown; toolName?: string }>(part: T): T {
  return toolCallBlocked(part) ? { ...part, result: refusedCommandResult(part.result) } : part
}

/** A call that reported failure, from the part's flag or its result body.
 *  Explicit success beats stale envelope errors, as in individual rows. A
 *  blocked call did not fail: it never ran (`toolCallBlocked`). */
export function toolCallFailed(part: { isError?: boolean; result?: unknown; toolName?: string }): boolean {
  const result = parseMaybeObject(part.result)

  return (
    !isNeutralFailure(part.toolName, part.result) &&
    !isLeftOut(part.result) &&
    !toolCallBlocked(part) &&
    result.success !== true &&
    result.ok !== true &&
    Boolean(part.isError || result.success === false || result.ok === false || extractToolErrorMessage(part.result))
  )
}

/**
 * A failure or refusal the user still has to see. Gateway `tool.complete` carries
 * failures inside `result` (including non-zero `exit_code`) rather than setting
 * top-level `isError`, and a refused/blocked call never ran but still needs attention.
 */
export function failedCallNeedsUser(part: { isError?: boolean; result?: unknown; toolName?: string }): boolean {
  const exitCode = parseMaybeObject(part.result).exit_code

  return toolCallFailed(part) || toolCallBlocked(part) || (typeof exitCode === 'number' && exitCode !== 0)
}

export function unwrapToolPayload(value: unknown): unknown {
  const record = parseMaybeObject(value)

  for (const key of ['data', 'result', 'output', 'response', 'payload']) {
    const payload = record[key]

    if (payload !== undefined && payload !== null) {
      return payload
    }
  }

  return value
}

export function numberValue(value: unknown): null | number {
  const n = typeof value === 'number' ? value : Number(value)

  return Number.isFinite(n) ? n : null
}

export function formatDurationSeconds(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds < 0) {
    return ''
  }

  // Pick each unit from the value as displayed: 0.9996 s is not "1000ms", 59.7 s not "60s".
  if (Math.round(seconds * 1000) < 1000) {
    const ms = Math.max(1, Math.round(seconds * 1000))

    return `${ms}ms`
  }

  if (Math.round(seconds) < 60) {
    return `${seconds.toFixed(seconds >= 10 ? 0 : 1)}s`
  }

  const wholeSeconds = Math.round(seconds)
  const minutes = Math.floor(wholeSeconds / 60)
  const remSeconds = wholeSeconds % 60

  if (minutes < 60) {
    return remSeconds ? `${minutes}m ${remSeconds}s` : `${minutes}m`
  }

  const hours = Math.floor(minutes / 60)
  const remMinutes = minutes % 60

  return remMinutes ? `${hours}h ${remMinutes}m` : `${hours}h`
}
