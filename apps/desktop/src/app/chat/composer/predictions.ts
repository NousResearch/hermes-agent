import { atom, computed } from 'nanostores'

export interface ComposerPredictionScope {
  connectionId: string
  profile: string
  sessionId: string
}

/** The same opaque handle identifies a pending request and its eventual publication. */
export type ComposerPredictionHandle = symbol

interface Selection {
  index: number
  native: boolean
  sessionId: string
  text: string
  total: number
}

interface Receiver {
  accepts: (scope: ComposerPredictionScope) => boolean
  didWrite: (editor: HTMLElement, text: string) => void
  neighbor: (text: string, reverse: boolean) => null | string
  confirm: (text: string) => void
}

// One visible primary editor, one current publication. No persisted session stash.
let receiver: Receiver | null = null
let pending: { handle: ComposerPredictionHandle; scope: ComposerPredictionScope } | null = null
export const $predictionBatch = atom<{ handle: ComposerPredictionHandle; suggestions: string[] } | null>(null)
export const $predictionSelection = atom<Selection | null>(null)

export function invalidatePredictions() {
  pending = null
  $predictionBatch.set(null)
}

export function bindPredictionReceiver(next: Receiver) {
  receiver = next
  invalidatePredictions()
  return () => {
    if (receiver === next) {
      receiver = null
      invalidatePredictions()
      $predictionSelection.set(null)
    }
  }
}

/** Only a successful SDK write into an empty editor may be confirmed by the publishing plugin. */
export function notePredictionWrite(editor: HTMLElement, text: string) {
  receiver?.didWrite(editor, text)
}

export function predictionChoices(native: string | null, suggestions: readonly string[]) {
  const seen = new Set<string>()
  return (native ? [native, ...suggestions] : suggestions).filter(text => {
    const key = text.trim().replace(/\s+/gu, ' ').toLowerCase()
    if (seen.has(key)) {
      return false
    }
    seen.add(key)
    return true
  })
}

export function nextPrediction(choices: string[], text: string, reverse: boolean) {
  const index = choices.indexOf(text)
  if (index < 0 || choices.length < 2) {
    return null
  }
  return choices[(index + (reverse ? -1 : 1) + choices.length) % choices.length] ?? null
}

function ownsBatch(handle: ComposerPredictionHandle) {
  return typeof handle === 'symbol' && $predictionBatch.get()?.handle === handle
}

export const predictionHost = {
  /** Start before the first await. A refresh supersedes pending work, not the visible choices. */
  beginPredictions(scope: ComposerPredictionScope): ComposerPredictionHandle | null {
    if (!scope) {
      return null
    }
    const { connectionId, profile, sessionId } = scope
    const target = { connectionId, profile, sessionId }
    if (!receiver?.accepts(target)) {
      return null
    }
    const handle = Symbol('composer predictions')
    pending = { handle, scope: target }
    return handle
  },

  /** One publication per request, only on the binding that issued it. Never writes to the editor. */
  setPredictions(handle: ComposerPredictionHandle, suggestions: readonly string[]): boolean {
    if (
      !pending ||
      pending.handle !== handle ||
      !Array.isArray(suggestions) ||
      !suggestions.length ||
      suggestions.length > 8
    ) {
      return false
    }
    // Validate and copy before committing. Read the live request again after reading plugin data.
    const texts = Array.from(suggestions)
    if (texts.some(text => typeof text !== 'string' || !text.trim() || text.length > 16_384)) {
      return false
    }
    if (pending?.handle !== handle || !receiver?.accepts(pending.scope)) {
      return false
    }
    pending = null
    $predictionBatch.set({ handle, suggestions: texts.map(text => text.trim()) })
    return true
  },

  clearPredictions(handle: ComposerPredictionHandle): boolean {
    if (pending && pending.handle === handle) {
      pending = null
      return true
    }
    if (!ownsBatch(handle)) {
      return false
    }
    $predictionBatch.set(null)
    return true
  },

  /** For plugin-owned buttons: ask for a neighbor, then confirm a successful setDraft. */
  predictionNeighbor(handle: ComposerPredictionHandle, text: string, reverse = false) {
    return ownsBatch(handle) ? (receiver?.neighbor(text, reverse) ?? null) : null
  },
  notePredictionFill(handle: ComposerPredictionHandle, text: string) {
    if (ownsBatch(handle)) {
      receiver?.confirm(text)
    }
  },
  predictionSelection: computed($predictionSelection, selection => selection)
}
