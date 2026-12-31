/**
 * The production sink: the playback pipeline behind the delivery core's `SpeechSinkPort`.
 *
 * `playSpan` reports 'ended' only when playback was OBSERVED to finish, so the ledger commit that
 * follows records a real side effect. A clip stopped from outside the turn is 'interrupted', not
 * 'failed': the stop token is sampled around the play, and the core then neither retries the clip
 * nor counts it as failed.
 *
 * `playback` is a getter read at PLAY time, so a composer that moves to another profile or gateway
 * speaks with that owner's voice and route.
 */

import {
  discardSpeechPrefetch,
  playSpeechText,
  prefetchSpeechSpan,
  rekeySpeechPrefetch,
  stopVoicePlayback,
  voicePlaybackStopToken
} from '@/lib/voice-playback'
import { whilePlaybackPaused } from '@/lib/voice-playback-output'
import { audioTrace } from '@/lib/voice-playback-trace'
import { $voicePlaybackPaused } from '@/store/voice-playback'

import type { SinkSpan, SpeechSinkPort } from './types'

/** A clip that never ends still releases the turn after this long. */
const CLIP_HOLD_MS = 120_000

/** A turn that has spoken keeps this window's speaker until its next clip is overdue, so two chats
 *  with replies in flight do not alternate clip by clip. */
const TURN_HOLD_MS = 6_000
const TURN_POLL_MS = 400

let heldTurn: { turnId: string; until: number } | null = null

/** Wait while another turn holds this window's speaker. False when a Stop landed while waiting. */
async function waitForTurn(turnId: string, stopped: () => boolean): Promise<boolean> {
  while (heldTurn && heldTurn.turnId !== turnId && Date.now() < heldTurn.until) {
    if (stopped()) {
      return false
    }

    await new Promise(resolve => setTimeout(resolve, TURN_POLL_MS))
  }

  return true
}

const holdTurn = (turnId: string, ms: number) => {
  heldTurn = { turnId, until: Date.now() + ms }
}

// A pause must not let the hold lapse: on Resume the speaking turn keeps the speaker for a full
// hold again, so another chat's clip that waited through the pause cannot cut in.
$voicePlaybackPaused.listen(paused => {
  if (!paused && heldTurn) {
    heldTurn = { ...heldTurn, until: Math.max(heldTurn.until, Date.now() + TURN_HOLD_MS) }
  }
})

export function clearHeldTurnForTests(): void {
  heldTurn = null
}

export interface VoiceSinkOptions {
  /** The playback owner (connection/profile) and source, read at PLAY time. */
  playback: () => Parameters<typeof playSpeechText>[1]
  /** Injectable for tests. */
  play?: typeof playSpeechText
  /** Injectable for tests. */
  prefetch?: typeof prefetchSpeechSpan
  /** Injectable for tests. */
  discard?: typeof discardSpeechPrefetch
}

export function createVoicePlaybackSink(options: VoiceSinkOptions): SpeechSinkPort {
  const play = options.play ?? playSpeechText
  const prefetch = options.prefetch ?? prefetchSpeechSpan
  const discard = options.discard ?? discardSpeechPrefetch

  // One prefetch buffer per (turn, span): `playSpan` consumes exactly the one warmed for it.
  const prefetchKeyOf = (span: SinkSpan) => `${span.turnId}:${span.seq}`

  /** The turn whose clip another window took over (see `cutSpan`). */
  let cutTurn: string | null = null

  return {
    async playSpan(span) {
      cutTurn = null

      const stopsBefore = voicePlaybackStopToken()
      const stopped = () => voicePlaybackStopToken() !== stopsBefore || cutTurn === span.turnId

      // Paused: a new clip waits for Resume (the clip already playing is suspended in place).
      if (
        !(await whilePlaybackPaused(stopped)) ||
        !(await waitForTurn(span.turnId, stopped)) ||
        stopped()
      ) {
        return { outcome: 'interrupted', started: false }
      }

      // Held for the whole clip, then a short grace.
      holdTurn(span.turnId, CLIP_HOLD_MS)

      let played = false
      let heard = false
      let waited = false

      try {
        const playback = options.playback()

        played = await play(span.text, {
          ...playback,
          onBlocked: () => {
            waited = true

            return playback.onBlocked?.() ?? true
          },
          queued: true,
          // Labels this turn's audio in the trace; the ledger, not this id, decides what may play.
          utterance: span.turnId,
          onFirstAudio: () => {
            heard = true
          },
          // Consume the audio warmed for THIS span while the previous one played, if any.
          prefetchKey: prefetchKeyOf(span)
        })
      } catch (error) {
        // Every way to play it failed (playback has already told the user why): a miss the core
        // retries, unless part of the clip was already heard.
        audioTrace('span:error', `turn=${span.turnId} seq=${span.seq} ${String(error)}`)
      } finally {
        // A finished reply's last clip has no next clip to wait for, nor has one dropped before its tap.
        const over = span.last || stopped() || (waited && !played && !heard)

        holdTurn(span.turnId, over ? 0 : TURN_HOLD_MS)
      }

      if (stopped()) {
        return { outcome: 'interrupted', started: played || heard }
      }

      return { outcome: played ? 'ended' : 'failed', started: played || heard }
    },
    cutSpan(turnId) {
      cutTurn = turnId

      // Only the turn that holds the speaker is sounding; one still waiting for it just gives up.
      if (heldTurn?.turnId === turnId) {
        stopVoicePlayback('claim-lost')
      }
    },
    prefetchSpan(span) {
      prefetch(span.text, {
        ...options.playback(),
        attempt: 0,
        prefetchKey: prefetchKeyOf(span),
        utterance: span.turnId
      })
    },
    discardPrefetched(turnId) {
      discard(turnId)
    },
    rebindTurn(from, to) {
      if (heldTurn?.turnId === from) {
        heldTurn = { ...heldTurn, turnId: to }
      }

      rekeySpeechPrefetch(from, to)
    }
  }
}
