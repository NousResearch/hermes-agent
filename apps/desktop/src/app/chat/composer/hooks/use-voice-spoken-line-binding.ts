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
 *
 * `startChat` creates the chat for a call the voice answers itself (the same create a request
 * makes, `said` its preview): its first exchange does, so the call's lines show as it goes and
 * stay with the chat after it. A request made meanwhile waits for that chat and continues it.
 */
export function useVoiceSpokenLineBinding(
  $chat: ReadableAtom<null | string>,
  startChat?: (said: string) => Promise<unknown>
) {
  // The chat the draft's first exchange is creating, until it exists.
  const startingRef = useRef<null | Promise<unknown>>(null)
  // The draft's voice submission is creating its chat: the next chat this surface shows is it.
  const submittingFromDraftRef = useRef(false)
  const startChatRef = useRef(startChat)
  startChatRef.current = startChat

  const [draft] = useState(() =>
    createDraftSpokenLines(said => {
      const create = startChatRef.current

      if (!create || $chat.get() !== null) {
        draft.startFailed()

        return
      }

      submittingFromDraftRef.current = true
      const starting = create(said)
        .then(
          created => {
            // Not created (the user moved to another chat meanwhile): the draft's next exchange asks again.
            if (!created && $chat.get() === null) {
              submittingFromDraftRef.current = false
              draft.startFailed()
            }
          },
          () => {
            submittingFromDraftRef.current = false
            draft.startFailed()
          }
        )
        .finally(() => {
          if (startingRef.current === starting) {
            startingRef.current = null
          }
        })

      startingRef.current = starting
    })
  )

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

  /** Run a voice submission; from a fresh draft, the chat it creates adopts the draft's lines. A
   *  chat the call's first exchange is creating is the one it goes to, never a second one. */
  const submitFromVoice = async <T>(submit: () => Promise<T> | T): Promise<T> => {
    if (startingRef.current) {
      await startingRef.current
    }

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
