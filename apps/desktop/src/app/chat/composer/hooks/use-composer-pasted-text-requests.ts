import { type RefObject, useLayoutEffect, useRef } from 'react'

import { triggerHaptic } from '@/lib/haptics'

import { ackComposerAttachPastedText, type ComposerTarget, onComposerAttachPastedTextRequest } from '../focus'
import { useComposerSurfaceId } from '../scope'
import type { ChatBarProps } from '../types'
import { useComposerVisible } from '../visibility'

interface PendingPaste {
  cancel: () => void
  isCurrent: () => boolean
}

/**
 * Paste-to-focus: large plain-text pastes from an unfocused ⌘V/Ctrl+V ride the
 * bus into the owning composer's `onAttachPastedText` so focused and unfocused
 * pastes obey the same `large-paste.ts` threshold.
 *
 * Committed props/context sync into refs via `useLayoutEffect` so React Compiler
 * stays clean, suspended renders cannot publish uncommitted callbacks, and tile
 * re-renders never cancel an in-flight save. Non-target, hidden, and
 * non-matching-surface composers stay silent, `request.claimed` prevents a duplicate
 * same-target surface from double-attaching, `onInlineFallback` preserves session
 * ownership through synchronous inline fallback, and `isCurrent` / the
 * cancellation layout effect keep announced fresh-to-stored and restored
 * gone-session handoffs alive while cancelling on real chat switches or unmount.
 */
export function useComposerPastedTextRequests(
  target: ComposerTarget,
  onAttachPastedText: ChatBarProps['onAttachPastedText'],
  sessionKey: null | string | undefined,
  disabled = false,
  draftGenerationRef?: RefObject<number>,
  onInlineFallback?: (text: string) => void
) {
  const surfaceId = useComposerSurfaceId()
  const visible = useComposerVisible()

  const attachRef = useRef(onAttachPastedText)
  const disabledRef = useRef(disabled)
  const fallbackRef = useRef(onInlineFallback)
  const sessionKeyRef = useRef(sessionKey)
  const generationRef = useRef(draftGenerationRef)
  const visibleRef = useRef(visible)
  const surfaceIdRef = useRef(surfaceId)
  const pendingRef = useRef<Set<PendingPaste>>(new Set())

  useLayoutEffect(() => {
    attachRef.current = onAttachPastedText
    disabledRef.current = disabled
    fallbackRef.current = onInlineFallback
    sessionKeyRef.current = sessionKey
    generationRef.current = draftGenerationRef
    visibleRef.current = visible
    surfaceIdRef.current = surfaceId
  })

  useLayoutEffect(() => {
    let mounted = true
    const pending = pendingRef.current

    const off = onComposerAttachPastedTextRequest(request => {
      const attach = attachRef.current
      const fallback = fallbackRef.current

      if (
        !visibleRef.current ||
        (!attach && !fallback) ||
        request.target !== target ||
        request.claimed ||
        request.surfaceId !== surfaceIdRef.current
      ) {
        return
      }

      if (disabledRef.current) {
        if (fallback) {
          request.claimed = true
          ackComposerAttachPastedText(request.token, true)
        }

        return
      }

      request.claimed = true

      if (!attach) {
        fallback?.(request.text)
        ackComposerAttachPastedText(request.token, true)

        return
      }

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

      const settleFailure = () => {
        const currentFallback = fallbackRef.current

        if (currentFallback) {
          if (!disabledRef.current) {
            currentFallback(request.text)
          }

          ackComposerAttachPastedText(request.token, true)

          return
        }

        ackComposerAttachPastedText(request.token, false)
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
            ackComposerAttachPastedText(request.token, true)

            return
          }

          settleFailure()
        })
        .catch(() => {
          pending.delete(entry)

          if (!isCurrent()) {
            ackComposerAttachPastedText(request.token, true)

            return
          }

          settleFailure()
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
