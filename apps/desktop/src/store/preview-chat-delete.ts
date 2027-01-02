import { translateNow } from '@/i18n'

import { $confirmRequest, confirm } from './confirm'
import { $poppedBrowserTabIds, $previewTabs } from './preview'
import { currentSessionId } from './preview-ownership'
import { pagesUnsaved } from './preview-page-close'

/** Whether a page of this chat, which goes with it, holds something unsaved. Null: none is on. */
export function chatPagesUnsaved(storedSessionId: string): null | Promise<boolean> {
  const doomed = currentSessionId(storedSessionId)
  const tabs = $previewTabs.get().filter(tab => !tab.pinned && currentSessionId(tab.sessionId) === doomed)

  return pagesUnsaved(
    tabs.map(tab => tab.id),
    $poppedBrowserTabIds.get()
  )
}

let queue: Promise<unknown> = Promise.resolve()

/** Asks, one chat after the other, about those with something unsaved. */
function mayDelete(unsaved: Promise<boolean>): Promise<boolean> {
  const answer = queue.then(
    async () =>
      !(await unsaved) ||
      confirm({
        cancelLabel: translateNow('preview.web.leaveStay'),
        confirmLabel: translateNow('preview.web.leaveConfirm'),
        description: translateNow('preview.web.leaveAsk.chat'),
        destructive: true,
        title: translateNow('preview.web.leaveTitle')
      })
  )

  queue = answer

  return answer
}

/** `remove`, which starts at once unless a page of the chat has to be asked. A running "Delete chat?"
 *  has said it already (delete-chat-description.tsx). */
export const askingPages =
  <Rest extends unknown[]>(remove: (storedSessionId: string, ...rest: Rest) => Promise<void>) =>
  async (storedSessionId: string, ...rest: Rest): Promise<void> => {
    const unsaved = $confirmRequest.get()?.phase ? null : chatPagesUnsaved(storedSessionId)

    if (!unsaved || (await mayDelete(unsaved))) {
      await remove(storedSessionId, ...rest)
    }
  }
