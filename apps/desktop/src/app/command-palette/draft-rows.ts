import { useMemo, useState } from 'react'

import type { SessionInfo } from '@/hermes'
import type { Translations } from '@/i18n'
import { sessionTitle } from '@/lib/chat-runtime'
import { deriveDraftTitle } from '@/lib/draft-title'
import { Pencil } from '@/lib/icons'
import { requestComposerDraftSync, type SavedChatDraft, savedChatDrafts } from '@/store/composer'

/** Long enough to recognise a message, short enough for one palette line. */
const PREVIEW_CHARS = 120

type DraftCopy = Pick<Translations['commandCenter'], 'unsentDrafts' | 'unsentDraftsPlaceholder'>

type OpenChat = (sessionId: string) => (event?: { ctrlKey?: boolean; metaKey?: boolean; shiftKey?: boolean }) => void

export interface UnsentDraftRow {
  description: string
  id: string
  keywords: string[]
  label: string
  sessionId: string
}

/**
 * One palette row per chat holding a message you typed and never sent: the chat's own name, with
 * the unsent text under it. A chat the loaded lists do not know (an older or another profile's
 * chat) is named after its draft, the way an unsent new chat names its tab.
 */
export function unsentDraftRows(
  drafts: readonly SavedChatDraft[],
  chatTitle: (sessionId: string) => string | undefined
): UnsentDraftRow[] {
  return drafts.map(draft => {
    const flat = draft.text.split(/\s+/).join(' ').trim()
    const preview = flat.length > PREVIEW_CHARS ? `${flat.slice(0, PREVIEW_CHARS - 1)}…` : flat

    return {
      description: preview,
      id: `draft-${draft.sessionId}`,
      keywords: ['draft', 'unsent', flat],
      label: chatTitle(draft.sessionId) || deriveDraftTitle(draft.text) || draft.sessionId,
      sessionId: draft.sessionId
    }
  })
}

/**
 * The palette's Unsent drafts entry and page, read once per open (the palette body remounts per
 * open). The flush first lands the open chat's last keystrokes, which the composer saves on a
 * debounce, so a draft typed a moment ago is listed too. The root entry (with the count) only
 * shows while there is something to find; selecting a page row opens its chat as a chat row does.
 */
export function useUnsentDrafts(rows: readonly SessionInfo[], openChat: OpenChat, copy: DraftCopy) {
  const [drafts] = useState(() => {
    requestComposerDraftSync('flush')

    return savedChatDrafts()
  })

  return useMemo(() => {
    const titles = new Map(rows.map(row => [row.id, sessionTitle(row)] as const))

    const items = unsentDraftRows(drafts, id => titles.get(id)).map(row => ({
      description: row.description,
      icon: Pencil,
      id: row.id,
      keywords: row.keywords,
      label: row.label,
      runWithEvent: openChat(row.sessionId)
    }))

    const entry = items.length
      ? [
          {
            detail: String(items.length),
            icon: Pencil,
            id: 'nav-drafts',
            keywords: ['draft', 'drafts', 'unsent', 'unfinished', 'message'],
            label: copy.unsentDrafts,
            to: 'drafts'
          }
        ]
      : []

    return {
      entry,
      page: { groups: [{ items }], placeholder: copy.unsentDraftsPlaceholder, title: copy.unsentDrafts }
    }
  }, [copy, drafts, openChat, rows])
}
