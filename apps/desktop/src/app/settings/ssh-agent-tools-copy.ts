import { useI18n } from '@/i18n'
import { redesignCopy } from '@/i18n/redesign-copy'

export interface SshAgentToolsCopy {
  toggleTitle: string
  toggleDesc: string
  rowBadge: string
}

const en: SshAgentToolsCopy = {
  toggleTitle: 'Allow agent tools',
  toggleDesc: 'Let your agent run terminal and file tools on this machine over SSH.',
  rowBadge: 'Agent tools'
}

export const sshAgentToolsCopy = redesignCopy('sshAgentTools', { en })

export function useSshAgentToolsCopy(): SshAgentToolsCopy {
  return sshAgentToolsCopy(useI18n().locale)
}
