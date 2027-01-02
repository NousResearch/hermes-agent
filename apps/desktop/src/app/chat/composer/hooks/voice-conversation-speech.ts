import { type RefObject, useCallback, useEffect, useRef, useState } from 'react'

import type { SpeechStreamSession } from '@/lib/voice-playback'
import { capSpokenReply, cutReplyClosing } from '@/lib/voice-reply-length'
import { $voiceLongReplyWords } from '@/store/voice-prefs'

export interface PendingVoiceResponse {
  id: string
  pending: boolean
  text: string
}

/**
 * The reply a speech session is bound to, as it reads now; null once it is gone (consumed).
 * The post-turn hydrate re-keys a live row (`assistant-stream-*`) under its durable id, and a
 * quick answer is often re-keyed before its speech fed a word (the acknowledgement still
 * playing). A reply that continues the text already fed is the same reply: matching on the id
 * alone read the re-key as "reply vanished" and closed the speech before it said anything.
 */
export function boundVoiceResponse(
  pendingResponse: () => PendingVoiceResponse | null,
  responseId: string,
  fedText: string
): PendingVoiceResponse | null {
  const response = pendingResponse()

  return response && (response.id === responseId || response.text.startsWith(fedText)) ? response : null
}

/** Push any new reply text into the live session; finish when complete. */
export function feedVoiceConversationSpeech(
  speechSession: RefObject<SpeechStreamSession | null>,
  activeResponseId: RefObject<string | null>,
  responseId: string,
  pendingResponse: () => PendingVoiceResponse | null,
  spokenSource: RefObject<string>,
  busy: RefObject<boolean>
) {
  const session = speechSession.current

  if (!session || activeResponseId.current !== responseId) {
    return
  }

  const response = boundVoiceResponse(pendingResponse, responseId, spokenSource.current)

  if (response) {
    // A long reply is cut where speech stops (lib/voice-reply-length.ts); text already fed stays fed.
    if (response.text.length > spokenSource.current.length) {
      session.append(response.text.slice(spokenSource.current.length))
      spokenSource.current = response.text
    }

    if (!response.pending) {
      // A sealed interim is a committed boundary even while its tool runs.
      // Keep the session open for the next bubble, but speak this tail now.
      if (busy.current) {
        session.flush?.()
      } else {
        session.finish()
      }
    }
  } else if (!busy.current) {
    // Reply consumed/vanished while we were speaking — close out the turn.
    session.finish()
  }
}

/** How long a reply held for an aside's follow-up turn (see useSpokenReply) waits, once the turn has
 *  ended, for that follow-up to show before it is spoken after all. */
const ASIDE_FOLLOW_UP_WAIT_MS = 5_000

interface SpokenReplySources {
  /** The tool Hermes is running right now, if any. */
  activeToolLabel?: () => null | string
  /** How many spoken-aside rows (`ChatMessage.voiceAside`) the chat holds. */
  asideRows?: () => number
  busy: boolean
  pendingReply: () => PendingVoiceResponse | null
  voiceCopy: { fullAnswerInChat: string }
}

/** A reply held for an aside's follow-up turn, by turn identity: how many spoken-aside rows the
 *  chat held when the aside was sent. The follow-up's row is the next one; until it shows, whatever
 *  reply reads is the turn's own answer (whatever id a refresh gives it). */
interface AsideHold {
  asideRows: number
  released: boolean
}

/**
 * What is spoken of the reply: a long one (lib/voice-reply-length.ts) up to its cut, then a pointer
 * to the chat and the question it asks. Both speech paths and the echo guard read this, never the
 * raw reply. The closing waits for the whole reply: only then is its last question known.
 *
 * `holdForAside`: an aside reached the turn while no tool ran, so the turn was writing (or
 * about to write) its final answer and cannot take the aside any more; the gateway runs it as a
 * follow-up turn told the answer was never heard, which answers again. That reply is not spoken
 * (`held()`) while the follow-up may still come: until its row shows (the selector then lets the
 * follow-up's reply alone be heard), a tool runs (the turn went on and the aside joins it), or
 * ASIDE_FOLLOW_UP_WAIT_MS after the turn ended.
 */
export function useSpokenReply({ activeToolLabel, asideRows, busy, pendingReply, voiceCopy }: SpokenReplySources) {
  const [hold, setHold] = useState<AsideHold | null>(null)
  const fullAnswerInChat = voiceCopy.fullAnswerInChat
  const toolRunning = useCallback(() => Boolean(activeToolLabel?.()), [activeToolLabel])
  // The word cap of the reply being spoken, read once (see `replyWords`).
  const capRef = useRef<null | { id: string; words: number }>(null)

  /** The reply's word cap (`voice.long_reply_words`), read when the reply first shows and held for
   *  all of it: the speech paths only append, so a cap lowered mid-reply would cut the text back
   *  under what was already fed and the closing question would never reach the voice. The next
   *  reply reads the setting afresh. */
  const replyWords = useCallback((id: string): number => {
    if (capRef.current?.id !== id) {
      capRef.current = { id, words: $voiceLongReplyWords.get() }
    }

    return capRef.current.words
  }, [])

  const held = useCallback(() => {
    if (!hold || hold.released) {
      return false
    }

    if (toolRunning()) {
      hold.released = true

      return false
    }

    if ((asideRows?.() ?? 0) !== hold.asideRows) {
      hold.released = true

      return false
    }

    return pendingReply() !== null
  }, [asideRows, hold, pendingReply, toolRunning])

  useEffect(() => {
    if (!hold || busy) {
      return undefined
    }

    const timer = window.setTimeout(
      () => setHold(current => (current === hold ? null : current)),
      ASIDE_FOLLOW_UP_WAIT_MS
    )

    return () => window.clearTimeout(timer)
  }, [busy, hold])

  const pendingResponse = useCallback((): null | PendingVoiceResponse => {
    const reply = held() ? null : pendingReply()
    const capped = reply && capSpokenReply(reply.text, { streaming: reply.pending, maxWords: replyWords(reply.id) })

    if (!reply || !capped?.cut) {
      return reply
    }

    return {
      ...reply,
      text: reply.pending ? capped.text : `${capped.text}\n\n${cutReplyClosing(capped, fullAnswerInChat)}`
    }
  }, [fullAnswerInChat, held, pendingReply, replyWords])

  const holdForAside = useCallback(() => {
    if (!toolRunning()) {
      setHold({ asideRows: asideRows?.() ?? 0, released: false })
    }
  }, [asideRows, toolRunning])

  return { held, holdForAside, pendingResponse }
}
