// The language a voice conversation is held in, and the app's own spoken lines ("One moment.") in it.

import { useCallback, useMemo, useRef, useState } from 'react'

import type { OwnerScope } from '@/api/client'
import { bundledCatalog, loadBundledCatalog } from '@/i18n/catalog'
import type { BundledLocale } from '@/i18n/types'
import { warmVoiceAcks } from '@/lib/voice-ack-cache'
import { type SpokenLanguage, spokenLanguage } from '@/lib/voice-spoken-language'
import { itSpokenLines, type SpokenLines } from '@/lib/voice-spoken-lines'

const loadedLines = (language: BundledLocale): null | SpokenLines =>
  bundledCatalog(language)?.notifications.voice ?? null

/** `language`'s lines, now when they are in memory, else once its catalog loaded (null: it could not). */
function linesIn(language: SpokenLanguage): null | Promise<null | SpokenLines> | SpokenLines {
  if (language === 'it') {
    return itSpokenLines
  }

  return (
    loadedLines(language) ??
    loadBundledCatalog(language).then(
      catalog => catalog?.notifications.voice ?? null,
      () => null
    )
  )
}

/** The first acknowledgements a turn can need. */
export const firstAcks = (lines: SpokenLines) => [lines.ackCode, lines.ackDefault, lines.ackWeb]

const baseOf = (language: string) => language.split('-')[0]

/**
 * The spoken lines follow the user: every utterance that clearly is in a language switches to it, one
 * that does not say ("OK", a name) changes nothing. Until one does, and for a language the app has no
 * lines in, they are the interface's (`uiLines`).
 */
export function useConversationLanguage(uiLines: SpokenLines, uiLocale: string | undefined) {
  const [spoken, setSpoken] = useState<null | SpokenLines>(null)
  const languageRef = useRef<null | string>(null)
  const ui = uiLocale ?? 'en'

  /** A new call: nothing was said yet. */
  const reset = useCallback(() => {
    languageRef.current = null
    setSpoken(null)
  }, [])

  /** The user said `transcript`: their language's lines are ready for the answer to it. */
  const heard = useCallback(
    (transcript: string, owner: OwnerScope) => {
      const now = languageRef.current ?? ui
      const language = spokenLanguage(transcript, ui, now)

      if (!language || language === now) {
        return
      }

      // The interface also knows which Chinese its user reads.
      if (language === 'other' || baseOf(language) === baseOf(ui)) {
        reset()

        return
      }

      languageRef.current = language

      const use = (lines: null | SpokenLines) => {
        if (lines && languageRef.current === language) {
          setSpoken(lines)
          void warmVoiceAcks(firstAcks(lines), owner)
        }
      }

      const lines = linesIn(language)

      if (lines instanceof Promise) {
        void lines.then(use)
      } else {
        use(lines)
      }
    },
    [reset, ui]
  )

  return useMemo(() => ({ heard, lines: spoken ?? uiLines, reset }), [heard, reset, spoken, uiLines])
}
