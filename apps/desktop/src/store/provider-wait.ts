import { atom, computed } from 'nanostores'

const keyFor = (sessionId: string | null | undefined): string => sessionId ?? ''

export const $providerWaitSessions = atom<Record<string, string>>({})

export function sessionProviderWait(sessionId: null | string) {
  return computed($providerWaitSessions, sessions => sessions[keyFor(sessionId)] ?? '')
}

export function setSessionProviderWait(sessionId: string | null | undefined, text: string): void {
  const key = keyFor(sessionId)
  const sessions = $providerWaitSessions.get()
  const nextText = text.trim()

  if (!nextText) {
    if (!(key in sessions)) {
      return
    }

    const next = { ...sessions }
    delete next[key]
    $providerWaitSessions.set(next)

    return
  }

  if (sessions[key] === nextText) {
    return
  }

  $providerWaitSessions.set({ ...sessions, [key]: nextText })
}

/** Sessions whose model has opened a thinking block and put nothing on screen since. Providers often send the block's
 * text only once the thinking is over, so without this a model at work reads as one that has not answered yet. */
export const $thinkingSessions = atom<Record<string, true>>({})

export function sessionModelThinking(sessionId: null | string) {
  return computed($thinkingSessions, sessions => sessions[keyFor(sessionId)] ?? false)
}

export function setSessionModelThinking(sessionId: string | null | undefined, thinking: boolean): void {
  const key = keyFor(sessionId)
  const { [key]: current, ...rest } = $thinkingSessions.get()

  if (Boolean(current) !== thinking) {
    $thinkingSessions.set(thinking ? { ...rest, [key]: true } : rest)
  }
}

/** Sessions whose model has answered while the gateway still runs end-of-turn work. The turn is not over: this only
 * words the wait. An older gateway never says so, and its wait reads as before. */
export const $finishingSessions = atom<Record<string, true>>({})

export function sessionFinishing(sessionId: null | string) {
  return computed($finishingSessions, sessions => sessions[keyFor(sessionId)] ?? false)
}

export function setSessionFinishing(sessionId: string | null | undefined, finishing: boolean): void {
  const key = keyFor(sessionId)
  const { [key]: current, ...rest } = $finishingSessions.get()

  if (Boolean(current) !== finishing) {
    $finishingSessions.set(finishing ? { ...rest, [key]: true } : rest)
  }
}

export function clearSessionProviderWait(sessionId: string | null | undefined): void {
  setSessionProviderWait(sessionId, '')
  setSessionModelThinking(sessionId, false)
  setSessionFinishing(sessionId, false)
}

export function clearAllProviderWaits(): void {
  $providerWaitSessions.set({})
  $thinkingSessions.set({})
  $finishingSessions.set({})
}

/** Only the core's explained wait/reconnect frames belong in Desktop's status
 * row. Generic kawaii spinner rewrites remain presentation noise. */
export function providerWaitText(text: string): string {
  const value = text.trim()

  return /^(?:⏳|⚠|↻|⚙|🌐)\s*(?:(?:still\s+)?waiting on|waiting for network|loading|processing prompt|no (?:output|response)|model returned|rate limited|provider (?:overloaded|temporarily unavailable))/i.test(
    value
  )
    ? value
    : ''
}

/** The host a `🌐 Waiting for network` frame names (agent/turn_recovery_autorecover._announce_wait), or null for every
 * other frame. The surface words the wait itself: the frame's own hint is a terminal's, in English. */
export function parseNetworkWait(text: string): null | string {
  return /^🌐\s*waiting for network\s+—\s+can't reach (\S+?)\.(?:\s|$)/iu.exec(text.trim())?.[1] ?? null
}

/** A chat was attached: `notice` is the wait its running turn is in now (`CanonicalSnapshot.wait_notice`). This window
 * may have missed the frame that said so, or the one that ended it. An older gateway sends no field: keep what we have. */
export function adoptSnapshotWait(sessionId: string, notice: unknown): void {
  if (notice !== undefined) {
    setSessionProviderWait(sessionId, typeof notice === 'string' ? providerWaitText(notice) : '')
  }
}

/** Parse a managed-local progress frame into bar-renderable parts, or null
 * for every other wait frame. Two shapes, both minted by the backend's
 * _managed_local_load_notice (the percents are real — per-tensor load
 * callback / live prefill counter — so a determinate bar is honest):
 *   "⏳ loading <model> into memory — 43% …"  -> kind: 'load'
 *   "⚙ processing prompt — 31%"               -> kind: 'prefill'
 * A percentless prefill frame ("⚙ processing prompt") parses with
 * percent: null and renders as label-only, no fake bar. */
export function parseModelLoadWait(
  text: string
): null | { kind: 'load' | 'prefill'; model: string; percent: null | number } {
  const value = text.trim()
  const load = /^⏳\s*loading\s+(.+?)\s+into memory\s+—\s+(\d{1,3})%/i.exec(value)

  if (load) {
    return {
      kind: 'load',
      model: load[1],
      percent: Math.max(0, Math.min(100, Number(load[2])))
    }
  }

  const prefill = /^⚙\s*processing prompt(?:\s+—\s+(\d{1,3})%)?/i.exec(value)

  if (prefill) {
    return {
      kind: 'prefill',
      model: '',
      percent: prefill[1] === undefined ? null : Math.max(0, Math.min(100, Number(prefill[1])))
    }
  }

  return null
}
