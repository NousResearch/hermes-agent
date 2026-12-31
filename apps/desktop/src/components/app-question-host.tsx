import { useEffect } from 'react'

import { $confirmRequest, confirm, type PendingConfirm, settleConfirm } from '@/store/confirm'

/**
 * Asks what the main process wants to know before a quit, a close or an update loses something
 * (electron/app-question.ts). Mounted beside ConfirmHost, so a shell that is not up never says "shown" and the
 * main process asks in a native box instead.
 */
export function AppQuestionHost() {
  useEffect(() => {
    let asked: null | { id: number; pending: null | PendingConfirm } = null

    return window.hermesDesktop?.onAppQuestion?.(({ id, prompt }) => {
      if (!prompt) {
        if (asked?.id === id && asked.pending) {
          settleConfirm(false, asked.pending)
        }

        return
      }

      // confirm() would answer no without showing anything.
      if ($confirmRequest.get()?.phase) {
        return
      }

      const [cancelLabel, confirmLabel] = prompt.buttons

      const answer = confirm({
        cancelLabel,
        confirmLabel,
        description: prompt.detail,
        destructive: true,
        overEverything: true,
        safeDefault: true,
        title: prompt.message
      })

      asked = { id, pending: $confirmRequest.get() }
      window.hermesDesktop?.replyToAppQuestion?.(id, 'shown')
      void answer.then(leaves => window.hermesDesktop?.replyToAppQuestion?.(id, leaves ? 'confirm' : 'keep'))
    })
  }, [])

  return null
}
