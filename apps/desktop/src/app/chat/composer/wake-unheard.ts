import { useStore } from '@nanostores/react'

import { useI18n } from '@/i18n'
import { defaultAgentDisplayName } from '@/store/profile'
import { $wakeWord, wakeWordUnheard } from '@/store/wake-word'

/** "hey josé" -> "Hey José": how the wake switches print a phrase. Words start after whitespace,
 *  not at `\b` (ASCII-only, so it would also capitalise the é in "josé"). */
export function titleCasePhrase(phrase: string): string {
  return phrase.replace(/(^|\s)(\p{L})/gu, (_, space: string, letter: string) => space + letter.toUpperCase())
}

/** What the wake switch says when the ear listens but cannot hear some agent's phrase, e.g.
 *  "The wake model can't recognise 'Hey José' (Hermes); …" — '' when every phrase is heard. */
export function useWakeUnheardNotice(): string {
  const { t } = useI18n()
  const unheard = wakeWordUnheard(useStore($wakeWord))

  if (!unheard.length) {
    return ''
  }

  const phrases = unheard
    .map(({ phrase, profile }) => `'${titleCasePhrase(phrase)}' (${defaultAgentDisplayName(profile)})`)
    .join(', ')

  return t.composer.wakeWordUnspellable(phrases)
}

/** A wake switch's notice: why it is not listening, else which agent phrase it cannot hear. */
export function useWakeNotice(notice: string): string {
  const unheard = useWakeUnheardNotice()

  return notice || unheard
}
