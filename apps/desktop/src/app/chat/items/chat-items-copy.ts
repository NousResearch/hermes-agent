import { useI18n } from '@/i18n'
import { redesignCopyLazy } from '@/i18n/redesign-copy'
import type { BundledLocale } from '@/i18n/types'

/** The kinds of thing a chat makes or finds. */
export type ChatItemKind = 'all' | 'artifacts' | 'files' | 'web'

/** The pane's tabs: the kinds, and the routines of the chat's agent (named by the Routines page). */
export type ChatItemsTab = ChatItemKind | 'routines'

/** The chat items pane's words (Figma 1083:8348 / 1095:9308). Redesign only, like the Library's. */
export interface ChatItemsCopy {
  pane: string
  tabs: Record<ChatItemKind, string>
  tabsLabel: string
  seeAll: (section: string) => string
  seeAllShort: string
  artifactsIntro: string
  madeForYou: string
  allItems: string
  itemsButton: (count: number) => string
  emptyTitle: string
  emptyDescription: string
  noChat: string
  version: (version: number) => string
  close: string
}

const en: ChatItemsCopy = {
  pane: 'Items',
  tabs: { all: 'All', artifacts: 'Library', files: 'Files', web: 'Web' },
  tabsLabel: 'Chat items',
  seeAll: section => `See all ${section}`,
  seeAllShort: 'See all',
  artifactsIntro: 'Pages, graphics and long code made in this chat. A new version of the same piece stays in one card.',
  madeForYou: 'Made for you',
  allItems: 'All items',
  itemsButton: count => `${count} ${count === 1 ? 'item' : 'items'}`,
  emptyTitle: 'Nothing here yet',
  emptyDescription: 'Pages, files and links the agent makes or finds in this chat show up here.',
  noChat: 'Open a chat to see what it made.',
  version: version => `v${version}`,
  close: 'Close'
}
async function loadChatItemsCopyLocale(locale: Exclude<BundledLocale, 'en'>): Promise<ChatItemsCopy> {
  const mod = await import('./chat-items-copy-locales')

  return locale === 'zh-hant' ? mod.zhHant : mod[locale]
}

export const chatItemsCopy = redesignCopyLazy('chatItems', en, loadChatItemsCopyLocale)

export function useChatItemsCopy(): ChatItemsCopy {
  return chatItemsCopy(useI18n().locale)
}
