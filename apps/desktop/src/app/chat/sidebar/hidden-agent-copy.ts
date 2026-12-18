import { useI18n } from '@/i18n'
import { redesignCopyLazy } from '@/i18n/redesign-copy'
import type { BundledLocale } from '@/i18n/types'

const en = {
  hiddenAgents: 'Hidden agents',
  hide: 'Hide from chat list',
  show: 'Show',
  showInChatList: 'Show in chat list',
  newChat: 'New chat with this agent',
  manageAgent: 'View and manage agent',
  actions: 'Agent actions',
  hiddenNotMuted: 'Hidden, not muted',
  hideDescription: 'Removes this agent from your chat list only. Its chats stay in search, and it keeps working.',
  notificationsContinue: 'Notifications still come through.',
  attentionExplanation: 'If it needs you, like an approval or a failed routine, a dot shows under Hidden agents.',
  restoreExplanation: 'Undo anytime from Hidden agents at the bottom of your chat list.',
  approval: 'Waiting for your approval',
  input: 'Needs input',
  failed: 'Failed',
  running: 'Running',
  unread: 'Unread'
}

export type HiddenAgentCopy = { [Key in keyof typeof en]: string }
async function loadHiddenAgentCopyLocale(locale: Exclude<BundledLocale, 'en'>): Promise<HiddenAgentCopy> {
  const mod = await import('./hidden-agent-copy-locales')

  return locale === 'zh-hant' ? mod.zhHant : mod[locale]
}

export const hiddenAgentCopy = redesignCopyLazy('hiddenAgent', en, loadHiddenAgentCopyLocale)

export function useHiddenAgentCopy(): HiddenAgentCopy {
  const { locale } = useI18n()

  return hiddenAgentCopy(locale)
}
