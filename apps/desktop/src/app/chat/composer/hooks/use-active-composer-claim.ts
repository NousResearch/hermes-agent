import { type RefObject, useEffect, useRef } from 'react'

import { OVERLAY_SURFACE } from '@/lib/keybinds/combo'

import {
  ackComposerInsert,
  claimActiveComposer,
  type ComposerFeature,
  type ComposerInsertMode,
  getActiveComposer,
  onComposerAttachImagesRequest,
  onComposerDictationRequest,
  onComposerDraftRequests,
  onComposerFocusRequest,
  onComposerInsertRequest
} from '../focus'

/** What a surface outside every chat answers while it holds the active-composer key. Each
 *  handler it passes is a feature the key covers; `available` can withdraw one for a moment
 *  (a locked input), and then that feature goes to the chat beside it instead of nowhere. */
export interface ActiveComposerClaim {
  /** The routing key `'active'` resolves to while the claim holds. */
  target: string
  /** Focus requests (the focus-composer key, type-to-focus with its first character). */
  focus: (typeChar?: string) => void
  /** The surface handles Escape itself, so the chats' Escape-to-stop stands down. */
  escape?: boolean
  /** Insert text (plugin `host.composer.insertText`, inserts aimed at the active composer). */
  insert?: (text: string, mode: ComposerInsertMode) => boolean
  /** Read and replace the draft (plugin `host.composer.getDraft` / `setDraft` with no id). */
  draft?: { read: () => string; write: (text: string) => boolean }
  /** Image blobs pasted while no input had focus. */
  attachImages?: (blobs: Blob[]) => void
  /** Start or stop dictation (the dictation key). */
  dictate?: () => void
  /** Withdraw a feature for a moment (a locked input): it then goes on to the chat. */
  available?: (feature: ComposerFeature) => boolean
}

const HANDLED: Partial<Record<ComposerFeature, (claim: ActiveComposerClaim) => boolean>> = {
  attachImages: claim => Boolean(claim.attachImages),
  // Caret and keyboard restores belong to the surface the user is working in.
  caret: () => true,
  dictation: claim => Boolean(claim.dictate),
  draft: claim => Boolean(claim.draft),
  escape: claim => Boolean(claim.escape),
  focus: () => true,
  insert: claim => Boolean(claim.insert)
}

/**
 * Hold the app's active-composer key for a surface that is not a chat while the user works in it:
 * a click or focus inside claims it, one anywhere else hands it back (an overlay opened over it
 * does not count as leaving). Requests routed to the key reach the surface's handlers; every
 * feature it does not answer resolves to the chat it took the key from, so nothing aimed at "the
 * active composer" lands nowhere. Caret and keyboard restores are always covered: while the claim
 * holds, no chat moves its caret or raises its keyboard behind the surface.
 */
export function useActiveComposerClaim(
  surface: RefObject<HTMLElement | null>,
  claim: ActiveComposerClaim
): { holds: () => boolean } {
  const current = useRef(claim)
  current.current = claim
  const { target } = claim
  const releaseRef = useRef<(() => void) | null>(null)

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- the live claim's release handle, not an atom mirror
  useEffect(() => {
    const covers = (feature: ComposerFeature) =>
      Boolean(HANDLED[feature]?.(current.current)) && (current.current.available?.(feature) ?? true)

    const follow = (event: Event) => {
      // A dialog, menu, popover or the palette opened over the room is not the user leaving it:
      // the key stays put, the same rule the floating composer's focus tracking applies.
      if (event.target instanceof Element && event.target.closest(OVERLAY_SURFACE)) {
        return
      }

      const room = surface.current
      const inside = Boolean(room && event.target instanceof Node && room.contains(event.target))

      if (inside && room) {
        // Re-claimed on every touch: a chat may have taken the key back in between.
        releaseRef.current = claimActiveComposer(target, room, covers)
      } else if (releaseRef.current) {
        releaseRef.current()
        releaseRef.current = null
      }
    }

    const offs = [
      onComposerFocusRequest(detail => {
        if (detail.target === target) {
          detail.claimed = true
          current.current.focus(detail.typeChar)
        }
      }),
      onComposerInsertRequest(detail => {
        if (detail.target === target) {
          ackComposerInsert(detail.token, current.current.insert?.(detail.text, detail.mode) ?? false)
        }
      }),
      onComposerAttachImagesRequest(detail => {
        if (detail.target === target) {
          current.current.attachImages?.(detail.blobs)
        }
      }),
      onComposerDictationRequest(requested => {
        if (requested === target) {
          current.current.dictate?.()
        }
      }),
      onComposerDraftRequests(
        { getIds: () => [], isActive: () => Boolean(current.current.draft) && getActiveComposer('draft') === target },
        {
          read: () => current.current.draft?.read() ?? null,
          write: text => current.current.draft?.write(text) ?? false
        }
      )
    ]

    window.addEventListener('pointerdown', follow, true)
    window.addEventListener('focusin', follow, true)

    return () => {
      offs.forEach(off => off())
      window.removeEventListener('pointerdown', follow, true)
      window.removeEventListener('focusin', follow, true)
      releaseRef.current?.()
      releaseRef.current = null
    }
  }, [surface, target])

  // Whether the user's last click or focus was inside the surface: work that settles later (a
  // transcript) moves focus back only while this holds, never out of the chat they moved to.
  return { holds: () => releaseRef.current !== null }
}
