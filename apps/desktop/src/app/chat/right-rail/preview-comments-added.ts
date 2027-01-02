import { $expandedPane } from '@/components/pane-shell/tree/expanded-pane'
import { translateNow } from '@/i18n'
import { sessionTitle } from '@/lib/chat-runtime'
import { notify } from '@/store/notifications'
import { $previewTabs } from '@/store/preview'
import { previewCommentOwner } from '@/store/preview-comment-owner'
import { currentSessionId } from '@/store/preview-ownership'
import { $selectedStoredSessionId, $sessions, sessionMatchesStoredId } from '@/store/session'

/** The chat, or the group chat, that the comments of `tabId`'s page went to. */
function chatName(tabId: string | undefined): string {
  const tab = $previewTabs.get().find(item => item.id === tabId)
  const owner = tab ? previewCommentOwner(tab) : 'active'
  const { conversationId, room } = owner === 'active' || !owner ? {} : { room: undefined, ...owner }
  const rooms = document.querySelectorAll<HTMLElement>('[data-preview-annotate-composer-key]')
  const group =
    room && [...rooms].find(one => one.dataset.previewAnnotateComposerKey === room)?.dataset.previewAnnotateGroup
  const chat = conversationId ?? currentSessionId($selectedStoredSessionId.get())
  const row = chat ? $sessions.get().find(session => sessionMatchesStoredId(session, chat)) : undefined

  return group || (row ? sessionTitle(row) : translateNow('settings.quickEntry.newSession'))
}

/** A page at full size hides the chat, and with it what adding the comments did. */
export function noteCommentsAdded(count: number, tabId: string | undefined): void {
  if ($expandedPane.get()) {
    notify({ kind: 'success', message: translateNow('preview.web.commentsAdded', count, chatName(tabId)) })
  }
}
