import { useEffect } from 'react'

import { type ComposerTarget, onComposerAttachTextRequest, requestComposerInsert } from '../focus'
import type { ChatBarProps } from '../types'

/** Text too long for the message box, sent from outside it: the same `.txt` attachment a long paste
 *  becomes, or inline when this chat cannot take the file. */
export function useComposerTextRequests(
  target: ComposerTarget,
  onAttachPastedText: ChatBarProps['onAttachPastedText'],
  sessionKey: null | string | undefined
) {
  useEffect(() => {
    if (!onAttachPastedText) {
      return
    }

    // A session switch tears this run down, so late text never lands in another chat.
    let active = true

    const off = onComposerAttachTextRequest(detail => {
      if (detail.handled || detail.target !== target) {
        return
      }

      detail.handled = true

      void Promise.resolve(onAttachPastedText(detail.text)).then(attached => {
        if (!attached && active) {
          requestComposerInsert(detail.text, { target })
        }
      })
    })

    return () => {
      active = false
      off()
    }
  }, [onAttachPastedText, sessionKey, target])
}
