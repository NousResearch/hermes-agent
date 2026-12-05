import { atom } from 'nanostores'

import { type Codec, persistentAtom } from '@/lib/persisted'

/**
 * SIDE CHAT — a second conversation that reads the main one, docked beside it.
 *
 * The side chat is a REAL session (its own transcript, model, tools): the app
 * seeds it with a snapshot of the main conversation and opens it as a session
 * tile, so everything a chat can do works there without a second chat engine.
 * Sharing is one-way by construction — the main conversation never receives
 * anything from the side thread.
 *
 * This module owns the renderer-only half: the composer dialog and the
 * conversation → side-session mapping. Creating the session needs the gateway
 * wiring, so that half arrives as a delegate (the same shape as
 * `sessionTileDelegate`).
 */
export interface SideChatSeed {
  /** The first message — the question, or the quoted selection to ask about. */
  question: string
  /** Attach the main conversation's transcript as context. */
  shareContext: boolean
}

export interface SideChatDelegate {
  /** Start a side chat for the active conversation, or front the existing one. */
  start(seed: SideChatSeed | null): Promise<void>
}

const MAPPING_KEY = 'hermes.desktop.sideChat.v1'
/** A conversation keeps a small window of past side chats; older entries fall off. */
const MAPPING_LIMIT = 40

const mappingCodec: Codec<Record<string, string>> = {
  decode: raw => {
    try {
      const parsed = JSON.parse(raw) as unknown

      if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
        return {}
      }

      return Object.fromEntries(
        Object.entries(parsed).filter((entry): entry is [string, string] => typeof entry[1] === 'string')
      )
    } catch {
      return {}
    }
  },
  encode: value => JSON.stringify(value)
}

/** Main stored session id → the side session it opened. */
export const $sideChatSessions = persistentAtom<Record<string, string>>(MAPPING_KEY, {}, mappingCodec)

export function sideChatSessionFor(mainStoredId: null | string | undefined): string | null {
  const key = mainStoredId?.trim()

  return key ? ($sideChatSessions.get()[key] ?? null) : null
}

/** Remember which side session belongs to a conversation (bounded, newest kept). */
export function rememberSideChatSession(mainStoredId: string, sideStoredId: string): void {
  const key = mainStoredId.trim()

  if (!key || !sideStoredId) {
    return
  }

  const current = $sideChatSessions.get()
  const next: Record<string, string> = { ...current, [key]: sideStoredId }
  const keys = Object.keys(next)

  if (keys.length > MAPPING_LIMIT) {
    for (const stale of keys.slice(0, keys.length - MAPPING_LIMIT)) {
      delete next[stale]
    }
  }

  $sideChatSessions.set(next)
}

/** Is this stored session one of the side chats (whatever conversation owns it)? */
export function isSideChatSession(storedId: null | string | undefined): boolean {
  const id = storedId?.trim()

  return Boolean(id) && Object.values($sideChatSessions.get()).includes(id as string)
}

/**
 * A closed side chat is a GONE side chat: dropping it from the mapping is what
 * lets the next "side chat" click start a fresh thread instead of fronting a
 * dead tab. The session itself is deleted by the caller that owns the gateway.
 */
export function forgetSideChatSession(storedId: null | string | undefined): void {
  const id = storedId?.trim()

  if (!id) {
    return
  }

  const current = $sideChatSessions.get()
  const next = Object.fromEntries(Object.entries(current).filter(([, side]) => side !== id))

  if (Object.keys(next).length !== Object.keys(current).length) {
    $sideChatSessions.set(next)
  }
}

/** The composer dialog: `question` prefills it (a selection, or empty). */
export const $sideChatPrompt = atom<{ open: boolean; question: string }>({ open: false, question: '' })

export function openSideChatPrompt(question = ''): void {
  $sideChatPrompt.set({ open: true, question })
}

export function closeSideChatPrompt(): void {
  const current = $sideChatPrompt.get()

  if (current.open) {
    $sideChatPrompt.set({ open: false, question: '' })
  }
}

let delegate: SideChatDelegate | null = null

export function setSideChatDelegate(next: SideChatDelegate | null): void {
  delegate = next
}

export function sideChatDelegate(): SideChatDelegate | null {
  return delegate
}

/**
 * The one entry point every surface calls. No seed = "bring me to my side
 * chat": the delegate fronts the one this conversation already has, and asks
 * for a question only when there is none yet.
 */
export function requestSideChat(seed: SideChatSeed | null = null): void {
  void delegate?.start(seed)
}
