import { useStore } from '@nanostores/react'

import { useI18n } from '@/i18n'
import { defaultAgentDisplayName } from '@/store/profile'
import { $wakeWord, wakeWordUnheard } from '@/store/wake-word'

/** "hey josé" -> "Hey José": how the wake switches print a phrase. Words start after whitespace,
 *  not at `\b` (ASCII-only, so it would also capitalise the é in "josé"). */
export function titleCasePhrase(phrase: string): string {
  return phrase.replace(/(^|\s)(\p{L})/gu, (_, space: string, letter: string) => space + letter.toUpperCase())
}

/** What the wake switch says about phrases the ear will not answer to, e.g. "The wake model can't
 *  recognise 'Hey José' (Hermes); …" or "'Hey Team' is also set for b; it opens a" — '' when every
 *  phrase is heard. */
export function useWakeUnheardNotice(): string {
  const { t } = useI18n()
  const wake = useStore($wakeWord)
  const unheard = wakeWordUnheard(wake)
  const c = t.composer
  const unsaved = wake.listening && wake.unsaved ? [c.wakeWordNotSaved(wake.unsaved)] : []
  const quoted = (phrase: string) => `'${titleCasePhrase(phrase)}'`

  const unspelled = unheard
    .filter(entry => entry.reason !== 'taken_by')
    .map(({ phrase, profile }) => `${quoted(phrase)} (${defaultAgentDisplayName(profile)})`)

  const taken = unheard
    .filter(entry => entry.reason === 'taken_by' && entry.taken_by)
    .map(({ phrase, profile, taken_by }) =>
      c.wakeWordPhraseTaken(quoted(phrase), defaultAgentDisplayName(profile), defaultAgentDisplayName(taken_by ?? ''))
    )

  return [...unsaved, ...(unspelled.length ? [c.wakeWordUnspellable(unspelled.join(', '))] : []), ...taken].join(' · ')
}

/** A wake switch's notice: which agent phrases it will not answer to, else why it is not listening. */
export function useWakeNotice(notice: string): string {
  const unheard = useWakeUnheardNotice()

  return unheard || notice
}
