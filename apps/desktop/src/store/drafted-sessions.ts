/**
 * Which saved chat a new chat became. Recorded once, when its first message
 * creates it; opening a chat from the draft's pane says nothing about this. Kept
 * with the window's own storage, so it is there again after a reload.
 */

const STORAGE_KEY = 'hermes.desktop.draftedSessions'
const MAX_KEPT = 200

function load(): Map<string, string> {
  try {
    const stored: unknown = JSON.parse(window.sessionStorage.getItem(STORAGE_KEY) ?? '[]')

    return new Map(Array.isArray(stored) ? (stored as [string, string][]) : [])
  } catch {
    return new Map()
  }
}

const drafted = load()

/** The saved chat the new chat `freshKey` became, once it was sent. */
export const draftedSession = (freshKey: string): string | undefined => drafted.get(freshKey)

export function recordDraftedSession(freshKey: string, storedId: string): void {
  if (drafted.has(freshKey)) {
    return
  }

  drafted.set(freshKey, storedId)

  try {
    window.sessionStorage.setItem(STORAGE_KEY, JSON.stringify([...drafted].slice(-MAX_KEPT)))
  } catch {
    // Known until the next reload, and unknown after it: comments are then refused.
  }
}
