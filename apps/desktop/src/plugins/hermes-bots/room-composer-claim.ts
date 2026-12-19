import {
  type ComposerFeature,
  type ComposerInsertMode,
  OVERLAY_SURFACE_SELECTOR,
  useActiveComposerClaim,
  useSurfaceDictation
} from '@hermes/plugin-sdk'
import { type Dispatch, type RefObject, type SetStateAction, useEffect, useRef } from 'react'

import { focusComposerEnd } from './group-chat-parts'

/** Text into the room's plain-text draft the way the chat composer places it: a block on its
 *  own line, inline after a space, a prefix in front. */
export function insertIntoRoomDraft(draft: string, text: string, mode: ComposerInsertMode): string {
  if (!draft) {
    return text
  }

  if (mode === 'prefix') {
    return `${text} ${draft}`
  }

  const separator = mode === 'block' ? '\n' : /\s$/.test(draft) ? '' : ' '

  return `${draft}${separator}${text}`
}

interface RoomComposerClaim {
  composer: RefObject<HTMLTextAreaElement | null>
  /** The room's route: its dictation records and transcribes on this connection and profile. */
  owner: { connectionId: string; profile: string }
  draft: string
  /** The composer takes no input right now (restoring, sending, a held send). */
  locked: boolean
  /** Send the draft (the strip's stop-and-send). */
  send: () => void
  setDraft: Dispatch<SetStateAction<string>>
  target: string
  /** Image pastes go through the room's upload when the room offers uploads. */
  upload: (files: File[]) => void
  uploads: boolean
}

// While the composer is locked these go on to the chat beside the room instead of nowhere.
const NEEDS_UNLOCKED = new Set<ComposerFeature>(['attachImages', 'dictation', 'insert'])

/**
 * The group room holds the app's active-composer key while the user works in it (a click or focus
 * inside claims it, one elsewhere hands it back), so a busy chat beside it in a split does not stop
 * on Escape there (#168618). Everything aimed at the active composer acts on the room's composer:
 * focus and type-to-focus, plugin inserts and drafts, pasted images (when the room uploads) and the
 * dictation key, whose transcript lands in the draft. Returns the dictation for its strip.
 */
export function useRoomComposerClaim(surface: RefObject<HTMLElement | null>, room: RoomComposerClaim) {
  const draft = useRef(room.draft)
  draft.current = room.draft
  const { composer, locked, setDraft, upload, uploads } = room
  const focusEnd = () => focusComposerEnd(composer)
  const claim = useRef<{ holds: () => boolean } | null>(null)

  // Work that settles later (a transcript) refocuses the room only while the user is still in it,
  // never pulling focus out of the chat they moved to meanwhile, nor out of a menu or dialog open
  // over the room (that would close it before the user picks).
  const focusIfHeld = () => {
    if (claim.current?.holds() && !document.activeElement?.closest(OVERLAY_SURFACE_SELECTOR)) {
      focusEnd()
    }
  }

  const place = (text: string, mode: ComposerInsertMode) => {
    setDraft(value => insertIntoRoomDraft(value, text, mode))
    focusIfHeld()
  }

  // Stop-and-send sends once the transcript is in the draft (the next render), not the stale one.
  const sendNext = useRef(false)
  const send = useRef(room.send)
  send.current = room.send

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- send-after-commit token, not an atom mirror
  useEffect(() => {
    if (sendNext.current) {
      sendNext.current = false
      send.current()
    }
  }, [room.draft])

  // A settled transcript is what the user said. A Send in flight owns the draft and replaces it
  // when it settles, so words arriving meanwhile wait and land once the composer is free again.
  const lockedNow = useRef(locked)
  lockedNow.current = locked
  const heldWords = useRef('')
  // Type-to-focus characters typed while the input is locked: the keyboard handler already took
  // them, so they wait for the draft too.
  const heldTyped = useRef('')

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- input held across a send, not an atom mirror
  useEffect(() => {
    if (locked || !(heldWords.current || heldTyped.current)) {
      return
    }

    const words = heldWords.current
    const typed = heldTyped.current
    heldWords.current = ''
    heldTyped.current = ''
    setDraft(value => (words ? insertIntoRoomDraft(value + typed, words, 'inline') : value + typed))

    if (claim.current?.holds() && !document.activeElement?.closest(OVERLAY_SURFACE_SELECTOR)) {
      focusComposerEnd(composer)
    }
  }, [composer, locked, setDraft])

  const settle = (text: string): boolean => {
    if (lockedNow.current) {
      heldWords.current = insertIntoRoomDraft(heldWords.current, text, 'inline')

      return false
    }

    place(text, 'inline')

    return true
  }

  const dictation = useSurfaceDictation({
    focusInput: focusIfHeld,
    onTranscript: settle,
    onTranscriptAndSend: text => {
      if (!text.trim()) {
        send.current()

        return
      }

      // Held words are not sent: the Send in flight already left with the draft it took.
      sendNext.current = settle(text)
    },
    owner: room.owner
  })

  claim.current = useActiveComposerClaim(surface, {
    attachImages: uploads
      ? blobs => upload(blobs.map(blob => new File([blob], 'pasted-image', { type: blob.type })))
      : undefined,
    // A take in progress keeps the dictation key, so the same key stops it.
    available: feature =>
      !locked || !NEEDS_UNLOCKED.has(feature) || (feature === 'dictation' && dictation.status !== 'idle'),
    dictate: dictation.dictate,
    draft: {
      read: () => draft.current,
      write: text => {
        if (locked) {
          return false
        }

        setDraft(text)

        return true
      }
    },
    escape: true,
    focus: typeChar => {
      if (typeChar && lockedNow.current) {
        heldTyped.current += typeChar
      } else if (typeChar) {
        setDraft(value => value + typeChar)
      }

      focusEnd()
    },
    insert: (text, mode) => {
      if (locked) {
        return false
      }

      place(text, mode)

      return true
    },
    target: room.target
  })

  return dictation
}
