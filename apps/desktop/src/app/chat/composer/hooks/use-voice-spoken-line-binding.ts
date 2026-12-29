import type { ReadableAtom } from 'nanostores'
import { useEffect, useRef, useState } from 'react'

import { $sessionStates } from '@/store/session-states'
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
 * The chat on screen when that create returns is the one it made (the create returns nothing
 * when the user moved to another chat meanwhile); until then a chat switch adopts nothing.
 */
export function useVoiceSpokenLineBinding(
  $chat: ReadableAtom<null | string>,
  startChat?: (said: string) => Promise<unknown>
) {
  // The chat the draft's first exchange is creating, until that create returns (`creatingRef`:
  // from the moment it is asked for, so a create that shows its chat at once adopts it once).
  const startingRef = useRef<null | Promise<unknown>>(null)
  const creatingRef = useRef(false)
  // The chat that create made (null when it made none).
  const startedChatRef = useRef<null | string>(null)
  // A request from the draft is creating its chat: the next chat this surface shows is it.
  const submittingFromDraftRef = useRef(false)
  // The call ended while the draft's chat was still being created: if none comes, its lines go too.
  const endedWhileCreatingRef = useRef(false)
  // Every chat this surface showed since mount (a draft is null too): a request that waited for the
  // call's chat proves it is still in the draft it was made in, not just a draft.
  const shownRef = useRef(0)
  const startChatRef = useRef(startChat)
  startChatRef.current = startChat

  const [draft] = useState(() => createDraftSpokenLines(said => startVoiceChat(said)))

  /** The draft's submission created no chat: an ended call's lines, or a draft the user left, are
   *  dropped (never filed in a later chat, nor in another draft the user came back to:
   *  `shownAtStart`); a call still in its draft asks again on its next exchange. */
  const creationFailed = (shownAtStart = shownRef.current) => {
    submittingFromDraftRef.current = false

    if (endedWhileCreatingRef.current || $chat.get() !== null || shownRef.current !== shownAtStart) {
      endedWhileCreatingRef.current = false
      draft.abandon()
    } else {
      draft.startFailed()
    }
  }

  const adopt = (chat: string) => {
    submittingFromDraftRef.current = false
    endedWhileCreatingRef.current = false
    draft.adopt(chat)
  }

  const startVoiceChat = (said: string) => {
    const create = startChatRef.current

    if (!create || $chat.get() !== null) {
      draft.startFailed()

      return
    }

    submittingFromDraftRef.current = true
    startedChatRef.current = null
    creatingRef.current = true
    const shownAtStart = shownRef.current
    const failed = () => creationFailed(shownAtStart)
    const starting = create(said)
      .then(created => {
        // The chat the create made, never the one on screen: the user can open another chat while
        // the create is still writing its title, after its chat was shown.
        const chat = typeof created === 'string' ? ($sessionStates.get()[created]?.storedSessionId ?? null) : null

        if (chat !== null) {
          startedChatRef.current = chat
          adopt(chat)
        } else {
          failed()
        }
      }, failed)
      .finally(() => {
        if (startingRef.current === starting) {
          startingRef.current = null
          creatingRef.current = false
        }
      })

    startingRef.current = starting
  }

  useEffect(
    () =>
      $chat.listen(chat => {
        shownRef.current += 1

        // A chat switch while the call's chat is being created: its create decides.
        if (chat === null || creatingRef.current) {
          return
        }

        if (submittingFromDraftRef.current) {
          submittingFromDraftRef.current = false
          endedWhileCreatingRef.current = false
          draft.adopt(chat)
        } else {
          draft.abandon()
        }
      }),
    [$chat, draft]
  )

  // While the call's chat is being created, its lines stay the draft's: filed there in the order said.
  const beginSpokenLine = (): VoiceSpokenLineSink =>
    (creatingRef.current ? null : voiceSpokenLineRecorder($chat.get())) ?? draft.recorder()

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
    if (submittingFromDraftRef.current) {
      endedWhileCreatingRef.current = true
    } else {
      draft.abandon()
    }
  }

  /** Run a voice submission; from a fresh draft, the chat it creates adopts the draft's lines. A
   *  chat the call's first exchange is creating is the one it goes to, never a second one; if the
   *  user left for another chat (or another draft) meanwhile, the request is dropped, never sent there. */
  const submitFromVoice = async <T>(submit: () => Promise<T> | T): Promise<T | undefined> => {
    if (startingRef.current) {
      const shown = shownRef.current
      await startingRef.current
      // Made: only into that chat. Not made: only from the very draft it was said in (another chat
      // and back to a blank draft is not that draft).
      const made = startedChatRef.current
      const sameSurface = made !== null ? $chat.get() === made : shownRef.current === shown

      if (!sameSurface) {
        return undefined
      }
    }

    submittingFromDraftRef.current = $chat.get() === null

    try {
      return await submit()
    } catch (error) {
      creationFailed()

      throw error
    }
  }

  return { beginSpokenLine, endSpokenLines, sendSpokenAside, submitFromVoice }
}
