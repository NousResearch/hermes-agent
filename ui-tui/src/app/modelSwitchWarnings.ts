import type { Msg } from '../types.js'

import type { GatewayEventHandlerContext } from './interfaces.js'
import { getUiState } from './uiStore.js'

const MAX_WARNING_SESSIONS = 64
const MAX_WARNINGS_PER_SESSION = 64

interface CachedWarning {
  message: Msg
  occurrence?: string
}

// Display-only rows: stored history never carries them, so a resume would drop them without this.
const warningsBySession = new Map<string, CachedWarning[]>()

function storeWarnings(session: string, warnings: CachedWarning[]): void {
  if (!warningsBySession.has(session) && warningsBySession.size >= MAX_WARNING_SESSIONS) {
    const oldest = warningsBySession.keys().next().value

    if (oldest !== undefined) {
      warningsBySession.delete(oldest)
    }
  }

  warningsBySession.set(session, warnings.slice(-MAX_WARNINGS_PER_SESSION))
}

/** Cache a warning for its stored session; null when this replay occurrence was already shown. */
export function rememberModelSwitchWarning(
  session: string,
  text: string,
  timestamp?: number,
  occurrence?: string
): Msg | null {
  const warnings = warningsBySession.get(session) ?? []

  if (occurrence && warnings.some(warning => warning.occurrence === occurrence)) {
    return null
  }

  const message: Msg = {
    role: 'system',
    text: `warning: ${text}`,
    ...(timestamp !== undefined && { createdAt: timestamp })
  }

  storeWarnings(session, [...warnings, { message, occurrence }])

  return message
}

/** `status.update` kind `model-switch-warning`: one transcript row per occurrence, nothing else
 *  (status line, busy turn and activity stay as they are). True when handled. */
export function showModelSwitchWarning(
  ev: { payload?: unknown; replay_epoch?: string; seq?: number; session_id?: string; type: string },
  { transcript }: Pick<GatewayEventHandlerContext, 'transcript'>
): boolean {
  const payload = ev.payload as { kind?: string; text?: string; timestamp?: null | number } | undefined

  if (ev.type !== 'status.update' || payload?.kind !== 'model-switch-warning') {
    return false
  }

  const { sid, storedSid } = getUiState()

  // During detach there is no transcript owner. Never infer one from focus alone.
  if (!sid || ev.session_id !== sid || !payload.text) {
    return true
  }

  const occurrence = ev.replay_epoch && ev.seq !== undefined ? `${ev.replay_epoch}:${ev.seq}` : undefined
  const row = rememberModelSwitchWarning(storedSid || sid, payload.text, payload.timestamp ?? undefined, occurrence)

  if (row) {
    transcript.appendMessage(row)
  }

  return true
}

/** A resume that maps the requested session onto its canonical successor carries its warnings along. */
export function migrateModelSwitchWarnings(fromSession: string, toSession: string): void {
  const source = warningsBySession.get(fromSession)

  if (!source?.length || !toSession || fromSession === toSession) {
    return
  }

  const merged: CachedWarning[] = []

  // The predecessor is older than the successor: bounding then drops the oldest rows.
  for (const warning of [...source, ...(warningsBySession.get(toSession) ?? [])]) {
    if (!warning.occurrence || !merged.some(existing => existing.occurrence === warning.occurrence)) {
      merged.push(warning)
    }
  }

  warningsBySession.delete(fromSession)
  storeWarnings(toSession, merged)
}

/** Put the session's warnings back into a stored transcript at their time, unless a stored row
 *  already represents one. */
export function restoreModelSwitchWarnings(session: string, transcript: Msg[]): Msg[] {
  const warnings = warningsBySession.get(session)

  if (!warnings?.length) {
    return transcript
  }

  const result = [...transcript]
  const claimed = new Set<Msg>()

  for (const { message } of warnings) {
    const stored = result.find(
      row =>
        !claimed.has(row) &&
        row.role === 'system' &&
        row.text === message.text &&
        (row.createdAt === undefined || message.createdAt === undefined || row.createdAt === message.createdAt)
    )

    if (stored) {
      claimed.add(stored)

      continue
    }

    const following = result.findIndex(
      row => row.createdAt !== undefined && message.createdAt !== undefined && row.createdAt > message.createdAt
    )

    result.splice(following < 0 ? result.length : following, 0, message)
    claimed.add(message)
  }

  return result
}
