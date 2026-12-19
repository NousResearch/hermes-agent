import { useI18n } from '@/i18n'
import { redesignCopy } from '@/i18n/redesign-copy'

const copy = {
  en: {
    disconnectedTitle: '{name} is disconnected',
    disconnectedHelp: 'Messages sent there won’t reach this agent until you reconnect.',
    duplicate: 'Duplicate agent',
    setDefault: 'Set as default agent',
    openInNewWindow: 'Open agent in new window',
    copyPath: 'Copy agent folder path',
    defaultUnavailable: 'Setting a default agent is unavailable for this machine in this app.'
  }
} satisfies { en: Record<string, string> }

export const overviewActionsCopy = redesignCopy('overviewActions', copy)

export function useOverviewActionsCopy() {
  const { locale } = useI18n()

  return overviewActionsCopy(locale)
}
