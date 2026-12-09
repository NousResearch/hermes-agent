import { useEffect } from 'react'

import { triggerHaptic } from '@/lib/haptics'

import { type ComposerTarget, onComposerAttachImagesRequest } from '../focus'
import type { ChatBarProps } from '../types'

/**
 * Paste-to-focus: clipboard images from an unfocused ⌘V ride the bus (the window dispatcher has no
 * handle on this composer's attachment scope). Same ingestion as a focused paste's image branch,
 * for the composer at `target` only.
 */
export function useComposerImageRequests(
  target: ComposerTarget,
  onAttachImageBlob: ChatBarProps['onAttachImageBlob'],
  sessionKey: null | string | undefined
) {
  useEffect(() => {
    if (!onAttachImageBlob) {
      return undefined
    }

    // Scoped to this effect run: a session switch (sessionKey dep) or unmount
    // tears the old subscription down, and an in-flight paste must stop before
    // its remaining blobs land in the new session's composer.
    let active = true
    const off = onComposerAttachImagesRequest(({ blobs, target: requested }) => {
      if (requested !== target) {
        return
      }

      triggerHaptic('selection')

      // Same ordered ingestion as the focused paste: await each attach so a
      // multi-image clipboard lands in paste order, and a refused image does
      // not stop the remaining ones.
      void (async () => {
        for (const blob of blobs) {
          if (!active) {
            return
          }

          try {
            await onAttachImageBlob(blob, () => active)
          } catch {
            // The attach path surfaces its own failure.
          }
        }
      })()
    })

    return () => {
      active = false
      off()
    }
  }, [onAttachImageBlob, sessionKey, target])
}
