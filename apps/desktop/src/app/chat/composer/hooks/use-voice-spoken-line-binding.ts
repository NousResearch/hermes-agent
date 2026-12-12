import type { ReadableAtom } from 'nanostores'
import { useEffect, useRef, useState } from 'react'

import {
  createDraftSpokenLines,
  noteVoiceAside,
  voiceSpokenLineRecorder,
  type VoiceSpokenLineSink
} from '@/store/voice-spoken-lines'

/**
 * Where the voice's spoken lines go for one composer (store/voice-spoken-lines.ts): the chat on
 * screen when a line begins, or, in a fresh draft, the chat this draft's own voice submission
 * creates. `$chat` is the surface's `$transcriptStoredId`. Leaving the draft any other way (opening
 * a chat, a new draft) drops what was said there, so it can never be filed in an unrelated chat.
 */
export function useVoiceSpokenLineBinding($chat: ReadableAtom<null | string>) {
  const [draft] = useState(createDraftSpokenLines)
  // The draft's voice submission is creating its chat: the next chat this surface shows is it.
  const submittingFromDraftRef = useRef(false)

  useEffect(
    () =>
      $chat.listen(chat => {
        if (chat === null) {
          return
        }

        if (submittingFromDraftRef.current) {
          submittingFromDraftRef.current = false
          draft.adopt(chat)
        } else {
          draft.abandon()
        }
      }),
    [$chat, draft]
  )

  const beginSpokenLine = (): VoiceSpokenLineSink => voiceSpokenLineRecorder($chat.get()) ?? draft.recorder()

  /** Send words said into the running turn as a voice aside: lines said from now on follow its row
   *  (which shows once stored), unless the turn refuses it. */
  const sendSpokenAside = async (send: () => Promise<boolean> | boolean): Promise<boolean> => {
    const undo = noteVoiceAside($chat.get())
    const accepted = await Promise.resolve(send()).catch(() => false)

    if (!accepted) {
      undo()
    }

    return accepted
  }

  /** The call ended: lines held in a fresh draft go only to a chat a submission of this call is
   *  creating now, never to whatever chat a later call's first request creates. */
  const endSpokenLines = () => {
    if (!submittingFromDraftRef.current) {
      draft.abandon()
    }
  }

  /** Run a voice submission; from a fresh draft, the chat it creates adopts the draft's lines. */
  const submitFromVoice = async <T>(submit: () => Promise<T> | T): Promise<T> => {
    submittingFromDraftRef.current = $chat.get() === null

    try {
      return await submit()
    } catch (error) {
      submittingFromDraftRef.current = false

      throw error
    }
  }

  return { beginSpokenLine, endSpokenLines, sendSpokenAside, submitFromVoice }
}
