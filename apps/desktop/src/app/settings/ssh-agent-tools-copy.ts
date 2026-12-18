import { type BundledLocale, useI18n } from '@/i18n'
import { redesignCopyLazy } from '@/i18n/redesign-copy'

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
async function loadSshAgentToolsCopyLocale(locale: Exclude<BundledLocale, 'en'>): Promise<SshAgentToolsCopy> {
  const mod = await import('./ssh-agent-tools-copy-locales')

  return locale === 'zh-hant' ? mod.zhHant : mod[locale]
}

export const sshAgentToolsCopy = redesignCopyLazy('sshAgentTools', en, loadSshAgentToolsCopyLocale)

export function useSshAgentToolsCopy(): SshAgentToolsCopy {
  return sshAgentToolsCopy(useI18n().locale)
}
