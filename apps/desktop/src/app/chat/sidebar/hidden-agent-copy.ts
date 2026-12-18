import { useI18n } from '@/i18n'
import { redesignCopy } from '@/i18n/redesign-copy'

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

type HiddenAgentCopy = { [Key in keyof typeof en]: string }

export const hiddenAgentCopy = redesignCopy('hiddenAgent', { en })

export function useHiddenAgentCopy(): HiddenAgentCopy {
  const { locale } = useI18n()

  return hiddenAgentCopy(locale)
}
