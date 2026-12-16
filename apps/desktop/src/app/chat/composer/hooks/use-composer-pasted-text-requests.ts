import { useEffect } from 'react'

import { triggerHaptic } from '@/lib/haptics'

import { ackComposerAttachPastedText, type ComposerTarget, onComposerAttachPastedTextRequest } from '../focus'
import type { ChatBarProps } from '../types'

/**
 * Paste-to-focus: large plain-text pastes from an unfocused ⌘V/Ctrl+V ride the
 * bus into the owning composer's `onAttachPastedText` so focused and unfocused
 * pastes obey the same `large-paste.ts` threshold.
 *
 * Non-target composers stay silent (never ack `false` for another pane's
 * target) and `request.claimed` prevents a duplicate same-target surface from
 * double-attaching. Unmount or a `sessionKey` switch cancels in-flight tokens
 * with `true` (suppressing inline fallback into the new session) while
 * `isCurrent()` stops `attachPastedText` from leaking a chip after `save()`
 * resolves.
 */
export function useComposerPastedTextRequests(
  target: ComposerTarget,
  onAttachPastedText: ChatBarProps['onAttachPastedText'],
  sessionKey: null | string | undefined,
  disabled = false
) {
  useEffect(() => {
    if (!onAttachPastedText || disabled) {
      return undefined
    }

    let active = true
    const pendingTokens = new Set<number>()

    const off = onComposerAttachPastedTextRequest(request => {
      if (request.target !== target || request.claimed) {
        return
      }

      request.claimed = true

      const { token } = request

      if (token !== undefined) {
        pendingTokens.add(token)
      }

      void Promise.resolve()
        .then(() => onAttachPastedText(request.text, () => active))
        .then(attached => {
          if (token !== undefined) {
            pendingTokens.delete(token)
          }

          if (!active) {
            ackComposerAttachPastedText(token, true)

            return
          }

          if (attached) {
            triggerHaptic('selection')
          }

          ackComposerAttachPastedText(token, attached === true)
        })
        .catch(() => {
          if (token !== undefined) {
            pendingTokens.delete(token)
          }

          ackComposerAttachPastedText(token, !active)
        })
    })

    return () => {
      active = false
      off()

      for (const token of pendingTokens) {
        ackComposerAttachPastedText(token, true)
      }

      pendingTokens.clear()
    }
  }, [disabled, onAttachPastedText, sessionKey, target])
}
