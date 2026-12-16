import { type RefObject, useEffect, useLayoutEffect, useRef } from 'react'

import { triggerHaptic } from '@/lib/haptics'

import { ackComposerAttachPastedText, type ComposerTarget, onComposerAttachPastedTextRequest } from '../focus'
import type { ChatBarProps } from '../types'

interface PendingPaste {
  cancel: () => void
  isCurrent: () => boolean
}

/**
 * Paste-to-focus: large plain-text pastes from an unfocused ⌘V/Ctrl+V ride the
 * bus into the owning composer's `onAttachPastedText` so focused and unfocused
 * pastes obey the same `large-paste.ts` threshold.
 *
 * Callback identity and `disabled` are read through render-updated refs so tile
 * re-renders never cancel an in-flight save. Non-target composers stay silent,
 * `request.claimed` prevents a duplicate same-target surface from double-attaching,
 * and `isCurrent` / the layout effect keep announced fresh-to-stored handoffs alive
 * while cancelling on real chat switches or unmount.
 */
export function useComposerPastedTextRequests(
  target: ComposerTarget,
  onAttachPastedText: ChatBarProps['onAttachPastedText'],
  sessionKey: null | string | undefined,
  disabled = false,
  draftGenerationRef?: RefObject<number>
) {
  const attachRef = useRef(onAttachPastedText)
  attachRef.current = onAttachPastedText
  const disabledRef = useRef(disabled)
  disabledRef.current = disabled
  const sessionKeyRef = useRef(sessionKey)
  sessionKeyRef.current = sessionKey
  const generationRef = useRef(draftGenerationRef)
  generationRef.current = draftGenerationRef
  const pendingRef = useRef<Set<PendingPaste>>(new Set())

  useEffect(() => {
    let mounted = true
    const pending = pendingRef.current

    const off = onComposerAttachPastedTextRequest(request => {
      const attach = attachRef.current

      if (disabledRef.current || !attach || request.target !== target || request.claimed) {
        return
      }

      request.claimed = true

      const startKey = sessionKeyRef.current
      const startGeneration = generationRef.current?.current
      let cancelled = false

      const isCurrent = () =>
        mounted &&
        !cancelled &&
        (generationRef.current ? generationRef.current.current === startGeneration : sessionKeyRef.current === startKey)

      const entry: PendingPaste = {
        cancel: () => {
          cancelled = true
          ackComposerAttachPastedText(request.token, true)
        },
        isCurrent
      }

      pending.add(entry)

      void Promise.resolve()
        .then(() => {
          if (!isCurrent()) {
            return false
          }

          return attach(request.text, isCurrent)
        })
        .then(attached => {
          pending.delete(entry)

          if (!isCurrent()) {
            ackComposerAttachPastedText(request.token, true)

            return
          }

          if (attached) {
            triggerHaptic('selection')
          }

          ackComposerAttachPastedText(request.token, attached === true)
        })
        .catch(() => {
          pending.delete(entry)
          ackComposerAttachPastedText(request.token, !isCurrent())
        })
    })

    return () => {
      mounted = false
      off()

      for (const entry of pending) {
        entry.cancel()
      }

      pending.clear()
    }
  }, [target])

  // `useComposerDraft` updates `draftGenerationRef.current` earlier in commit phase,
  // so cancelling here immediately aborts saves invalidated by a real chat switch
  // without cancelling announced fresh-to-stored handoffs.
  useLayoutEffect(() => {
    const currentGeneration = draftGenerationRef?.current

    if (currentGeneration === undefined && sessionKey === undefined && pendingRef.current.size === 0) {
      return
    }

    for (const entry of pendingRef.current) {
      if (!entry.isCurrent()) {
        pendingRef.current.delete(entry)
        entry.cancel()
      }
    }
  }, [draftGenerationRef, sessionKey])
}
