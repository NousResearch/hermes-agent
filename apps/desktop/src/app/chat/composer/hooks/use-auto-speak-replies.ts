import { useStore } from '@nanostores/react'
import { useEffect, useRef } from 'react'

import { usePaneVisible } from '@/components/pane-shell/pane-visibility'
import type { ChatMessage } from '@/lib/chat-messages'
import { isLiveTailReplyId, releaseUnplayedSpokenReply, spokenReplyOf, spokenSegmentKey } from '@/lib/spoken-reply'
import { playSpeechText, stopVoicePlayback } from '@/lib/voice-playback'
import { unlockSoundOnGesture } from '@/lib/voice-sound-gate'
import { ownsAmbientCue } from '@/store/ambient'
import { notifyError } from '@/store/notifications'
import { $dictating } from '@/store/voice-owner'
import { $voicePlayback } from '@/store/voice-playback'
import { $autoSpeakReplies } from '@/store/voice-prefs'

import { useComposerScope } from '../scope'

interface AutoSpeakReply {
  id: string
  pending: boolean
  text: string
  /** Text that identifies this message within its turn: the bubble's last text
   *  part. Hydration folds a tool-call turn into one bubble whose full text
   *  changes, but whose last text part is still this message. Defaults to `text`. */
  segmentText?: string
  /** Survives the live-id rewrite. Absent callers still speak; they just cannot join an in-flight play. */
  turnKey?: string
}

// Turns this window speaks for. The window that wins a turn's first message
// voices every later message of that turn, so a second, idle window cannot
// start the final reply over the first window's progress update.
const OWNED_TURNS_MAX = 64
const ownedTurns = new Set<string>()
const pendingTurnClaims = new Map<string, Promise<boolean>>()

async function claimSpeech(turnKey: string | undefined, claimKey: string): Promise<boolean> {
  if (turnKey && !ownedTurns.has(turnKey)) {
    let claim = pendingTurnClaims.get(turnKey)

    if (!claim) {
      // An interim and final can arrive before the first IPC claim settles.
      // They share this window's turn claim, but still claim each message separately.
      claim = ownsAmbientCue(`speak:turn:${turnKey}`)
        .then(owns => {
          if (pendingTurnClaims.get(turnKey) !== claim) {
            return false
          }

          if (owns) {
            ownedTurns.add(turnKey)

            if (ownedTurns.size > OWNED_TURNS_MAX) {
              ownedTurns.delete(ownedTurns.values().next().value!)
            }
          }

          return owns
        })
        .finally(() => {
          if (pendingTurnClaims.get(turnKey) === claim) {
            pendingTurnClaims.delete(turnKey)
          }
        })
      pendingTurnClaims.set(turnKey, claim)
    }

    if (!(await claim)) {
      return false
    }
  }

  return ownsAmbientCue(claimKey)
}

export function clearOwnedSpeechTurnsForTests(): void {
  ownedTurns.clear()
  pendingTurnClaims.clear()
}

interface UseAutoSpeakReplies {
  conversationActive: boolean
  failureLabel: string
  /** Mark the current last reply spoken — shared dedupe with the conversation consumer. */
  markSpoken: () => void
  /** Latest completed assistant reply, or null; `pending` true while still streaming. */
  pendingReply: () => AutoSpeakReply | null
  /** Re-arm on session switch so opening a chat never reads its existing last reply. */
  sessionId: string | null | undefined
}

// Replies auto-speak started reading. Turning read-aloud off (here or in another
// window) silences one of these mid-clip; a reply the user started by hand from
// the message's own button keeps playing.
const autoStartedReplies = new Set<string>()

/**
 * Pure-TTS auto-speak: when `voice.auto_tts` is on, read each completed assistant
 * turn aloud — no dictation, no conversation loop. Stays off while a full voice
 * conversation runs (it speaks replies itself) and never overlaps clips: a reply
 * landing mid-playback is held and spoken on the playback-idle edge. Always reads
 * the latest reply, so a backlog collapses to the newest.
 */
export function useAutoSpeakReplies({
  conversationActive,
  failureLabel,
  markSpoken,
  pendingReply,
  sessionId
}: UseAutoSpeakReplies) {
  const enabled = useStore($autoSpeakReplies)
  // Wake on THIS composer's transcript: a tile subscribed to the primary's
  // would never fire on its own replies (and would fire on someone else's).
  const { $messages, connectionId, profile } = useComposerScope()
  const latest = useRef({ connectionId, conversationActive, failureLabel, markSpoken, pendingReply, profile })
  latest.current = { connectionId, conversationActive, failureLabel, markSpoken, pendingReply, profile }
  const paneVisible = usePaneVisible()
  // Counts the views this composer has shown: a reply belongs to the one it arrived in.
  const viewRef = useRef(0)

  // Read-aloud on: any tap from here on (Send, the mic) lets later replies start by themselves.
  useEffect(() => (enabled ? unlockSoundOnGesture() : undefined), [enabled])

  // A reply still waiting for the browser's tap belongs to the chat it arrived in: once that chat,
  // its agent or its place on screen changes, or a call starts, a later tap must not speak it.
  useEffect(
    () => () => {
      viewRef.current += 1
      const { messageId, status } = $voicePlayback.get()

      if (status === 'blocked' && messageId !== null && autoStartedReplies.has(messageId)) {
        stopVoicePlayback()
      }
    },
    [connectionId, conversationActive, paneVisible, profile, sessionId]
  )

  useEffect(() => {
    if (!enabled) {
      const playback = $voicePlayback.get()

      if (
        playback.status !== 'idle' &&
        playback.source === 'read-aloud' &&
        playback.messageId !== null &&
        autoStartedReplies.has(playback.messageId)
      ) {
        stopVoicePlayback()
      }

      autoStartedReplies.clear()

      return undefined
    }

    // Don't read whatever reply already sits at the bottom when the toggle flips
    // on (or a chat opens) — consume it so only later replies are spoken.
    latest.current.markSpoken()

    let attemptSeq = 0
    let loaded = $messages.get().length > 0

    // The chat's rows can land after this view arms (launch, a second window, a slow gateway). A
    // stored reply in what it first loads is history, consumed like the reply above. A live one, or
    // any reply that shows up later, is new.
    const onTranscript = (messages: readonly ChatMessage[]) => {
      if (!loaded && messages.length > 0) {
        loaded = true

        const last = messages.findLast(message => message.role === 'assistant' && !message.hidden)

        if (last?.rowId !== undefined && !last.pending && !isLiveTailReplyId(last.id)) {
          latest.current.markSpoken()
        }
      }

      speakLatest()
    }

    const speakLatest = () => {
      const { connectionId, conversationActive, failureLabel, markSpoken, pendingReply, profile } = latest.current

      const { status } = $voicePlayback.get()

      // A reply waiting for a tap gives way to a newer one.
      if (conversationActive || $dictating.get() || (status !== 'idle' && status !== 'blocked')) {
        return
      }

      const reply = pendingReply()

      if (!reply || reply.pending) {
        return
      }

      const attempt = ++attemptSeq
      const view = viewRef.current

      markSpoken()
      const marked = spokenReplyOf(sessionId)
      // Only one window voices a turn when the same chat is open in several:
      // the turn's owner (see claimSpeech), then once per message. Keys are the
      // turn and its message text, not the row id: hydration rewrites the row
      // id, and a second claim would start a second clip. A turn with tool
      // calls speaks several messages, so the turn alone would let the first
      // message's claim refuse the final reply.
      const segmentKey = reply.turnKey ? spokenSegmentKey(reply.turnKey, reply.segmentText ?? reply.text) : null
      const claimKey = `speak:${segmentKey ?? reply.id}`

      void claimSpeech(reply.turnKey, claimKey).then(owns => {
        // A dictation that began meanwhile silences this reply like one already being read.
        if (attempt !== attemptSeq || $dictating.get()) {
          return
        }

        if (!owns) {
          // Another window owns this turn, or this message was already voiced.
          console.debug('[auto-speak] claim already taken', claimKey)

          return
        }

        autoStartedReplies.add(reply.id)
        // Dropped while it waited for a tap: gone for good, never spoken at some later update.
        let waited = false

        void playSpeechText(reply.text, {
          connectionId,
          messageId: reply.id,
          onBlocked: () => {
            waited = true

            // The chat may have changed while the browser was still being asked.
            return view === viewRef.current
          },
          profile,
          queue: true,
          source: 'read-aloud',
          ...(segmentKey ? { turnKey: segmentKey } : {})
        }).then(
          started => {
            if (!started && !waited && attempt === attemptSeq) {
              releaseUnplayedSpokenReply(sessionId, marked)
            }
          },
          error => {
            if (attempt === attemptSeq) {
              releaseUnplayedSpokenReply(sessionId, marked)
              notifyError(error, failureLabel)
            }
          }
        )
      })
    }

    // Re-check on a reply completing ($messages) and on the prior clip ending
    // ($voicePlayback → idle) or a dictation settling, which frees us to read the next held reply.
    const stops = [
      $messages.subscribe(onTranscript),
      $voicePlayback.listen(speakLatest),
      $dictating.listen(speakLatest)
    ]

    return () => {
      attemptSeq += 1
      stops.forEach(f => f())
    }
  }, [$messages, enabled, sessionId])
}
