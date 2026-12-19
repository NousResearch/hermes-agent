import { useI18n } from '@/i18n'
import { redesignCopy } from '@/i18n/redesign-copy'

const copy = {
  en: {
    newSessionIn: 'New chat in',
    blank: 'Start blank chat',
    blankHint: 'Uses the default agent on this machine.'
  }
} satisfies { en: { newSessionIn: string; blank: string; blankHint: string } }

export const newSessionCopy = redesignCopy('newSession', copy)

export function useNewSessionCopy() {
  const { locale } = useI18n()

  return newSessionCopy(locale)
}
