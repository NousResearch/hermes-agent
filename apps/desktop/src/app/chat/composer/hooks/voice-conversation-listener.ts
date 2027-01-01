// The listening half of a Voice Chat: one shared mic for the whole
// conversation, a live-STT stream per spoken turn, the adaptive end-of-turn
// hold, and per-turn timing marks. useVoiceConversation owns the turn loop;
// this owns what the loop hears and how fast it knows a turn is over.

import { atom, type WritableAtom } from 'nanostores'

import type { ResolvedOwner } from '@/hermes'
import { fetchVoiceClientConfigFor } from '@/lib/voice-client-direct'
import { endpointHoldMs } from '@/lib/voice-endpointing'
import type { SharedMic } from '@/lib/voice-shared-mic'
import { isVoiceStopCommand } from '@/lib/voice-stop-word'
import { beginVoiceTurnTiming, markVoiceTiming, type VoiceTurnTiming } from '@/lib/voice-timing'
import { startUtteranceStream, type UtteranceStream } from '@/lib/voice-utterance-stream'
import {
  $voiceEndpointMaxMs,
  $voiceEndpointMs,
  $voiceSilenceMs,
  $voiceSilenceOverrideMs,
  subscribeVoiceRecordingCap
} from '@/store/voice-prefs'

import { type MicRecorderErrorCopy, openSharedMic } from './use-mic-recorder'

/** One listening take (a normal turn or a barge capture). */
export interface ListenTake {
  timing: VoiceTurnTiming
  /** Speech onset: opens the live-STT stream (with pre-roll) when available. */
  speechStarted: () => void
  /** Live PCM from the shared mic while the take runs. */
  pushPcm: (chunk: ArrayBuffer) => void
  /** Quiet (ms) that ends this take, re-read every meter frame. */
  holdMs: () => number
  /** End of turn: the live final transcript, or null to transcribe the clip. `sent`: ended by hand. */
  finish: (sent?: boolean) => Promise<null | string>
  cancel: () => void
  /** The take's words are filed (or dropped): clear them, unless a newer take or call owns the line. */
  release: () => void
}

export interface ConversationListener {
  /** Partial transcript of the turn being spoken ('' between turns). */
  liveTranscript: WritableAtom<string>
  /** Resolve whether this conversation's owner has a live-STT wire. */
  probeStreaming: (owner: ResolvedOwner) => void
  ensureMic: (copy: MicRecorderErrorCopy, isCurrent: () => boolean) => Promise<SharedMic>
  /** `ensureMic` for a turn that runs without one (unmuted mid-turn). False when it did not open, or
   *  is being opened already. */
  reopenMic: (copy: MicRecorderErrorCopy, isCurrent: () => boolean) => Promise<boolean>
  currentMic: () => null | SharedMic
  releaseMic: () => void
  /** Off: the open mic hears silence from now on, while what it already heard is delivered. */
  setMicEnabled: (enabled: boolean) => void
  beginTake: (owner: ResolvedOwner) => ListenTake
}

/** A fixed minute cut continuous speech mid-sentence (#140482). As in dictation,
 *  zero disables the recording limit without disabling silence detection. */
export function voiceTurnCapMs(seconds: number): number {
  if (!Number.isFinite(seconds)) {
    return 60_000
  }

  return seconds > 0 ? Math.max(1, Math.trunc(seconds)) * 1000 : 0
}

export function armVoiceTurnCap(owner: ResolvedOwner, onLimit: () => void): () => void {
  // A late setting changes the deadline, not when the take started.
  const startedAt = performance.now()
  let timer: number | undefined
  const unsubscribe = subscribeVoiceRecordingCap(owner, seconds => {
    window.clearTimeout(timer)
    const limit = voiceTurnCapMs(seconds)

    timer = limit ? window.setTimeout(onLimit, Math.max(0, startedAt + limit - performance.now())) : undefined
  })

  return () => {
    unsubscribe()
    window.clearTimeout(timer)
  }
}

function legacyHold(): number {
  return $voiceSilenceMs.get()
}

/** `voiceAudible`: a reply is audible right now (the mic's talk-over evidence is read only then). */
export function createConversationListener(voiceAudible: () => boolean): ConversationListener {
  const liveTranscript = atom('')
  let mic: null | SharedMic = null
  let opening: null | Promise<SharedMic> = null
  let streaming = false
  // No live wire, but the host re-transcribes the turn for display-only words.
  let preview = false
  let probe = 0
  // The take whose words the live line shows: an older take settling late never clears a newer one's.
  let wordsOwner: null | object = null

  const releaseMic = () => {
    wordsOwner = null
    liveTranscript.set('')
    opening = null
    mic?.release()
    mic = null
  }

  const setMicEnabled = (enabled: boolean) =>
    mic?.stream.getTracks().forEach(track => {
      track.enabled = enabled
    })

  const ensureMic: ConversationListener['ensureMic'] = async (copy, isCurrent) => {
    if (mic && !mic.failed) {
      return mic
    }

    // A dead meter is not recovered in place: a fresh graph is what the old
    // per-turn reopen gave a device that hiccuped.
    releaseMic()
    const pending = openSharedMic(copy, isCurrent, voiceAudible)
    opening = pending

    try {
      const opened = await pending

      if (opening !== pending) {
        opened.release()
        throw new DOMException('Capture cancelled', 'AbortError')
      }

      mic = opened

      return opened
    } finally {
      opening = opening === pending ? null : opening
    }
  }

  const reopenMic: ConversationListener['reopenMic'] = async (copy, isCurrent) => {
    if (opening) {
      return false
    }

    const opened = await ensureMic(copy, isCurrent).catch(() => null)

    return opened !== null && isCurrent()
  }

  const probeStreaming = (owner: ResolvedOwner) => {
    const id = ++probe
    streaming = false
    preview = false
    void fetchVoiceClientConfigFor(owner)
      .then(config => {
        if (probe === id) {
          streaming = Boolean(config?.stt.streaming_conversation)
          preview = !streaming && Boolean(config?.stt.preview_conversation)
        }
      })
      .catch(() => undefined)
  }

  const beginTake = (owner: ResolvedOwner): ListenTake => {
    const timing = beginVoiceTurnTiming()
    let stream: null | UtteranceStream = null
    let lastHold = legacyHold()
    let done = false
    const token = {}

    wordsOwner = token
    liveTranscript.set('')

    const release = () => {
      if (wordsOwner === token) {
        wordsOwner = null
        liveTranscript.set('')
      }
    }

    const holdMs = () => {
      // Preview words lag the audio: they must not end a turn on their own, so the hold stays the
      // silence timer a take without live STT uses.
      lastHold =
        stream && !stream.preview
          ? endpointHoldMs(stream.partial(), {
              endpointMaxMs: $voiceEndpointMaxMs.get(),
              endpointMs: $voiceEndpointMs.get(),
              fixedMs: $voiceSilenceOverrideMs.get(),
              isStopPhrase: isVoiceStopCommand
            })
          : legacyHold()

      return lastHold
    }

    // The live words outlive the take's end: the caller releases them once the final transcript is in.
    const close = () => {
      done = true
    }

    return {
      timing,
      speechStarted: () => {
        markVoiceTiming(timing, 'speech_start')

        const shared = mic

        if (stream || done || !(streaming || preview) || !shared || shared.sampleRate <= 0) {
          return
        }

        stream = startUtteranceStream({
          onPartial: text => {
            if (!done && wordsOwner === token) {
              liveTranscript.set(text)
            }
          },
          owner,
          preRoll: shared.preRoll(),
          preview: !streaming,
          sampleRate: shared.sampleRate
        })
      },
      pushPcm: chunk => stream?.push(chunk),
      holdMs,
      finish: async (sent = false) => {
        const endpointAt = performance.now()
        timing.holdMs = lastHold
        markVoiceTiming(timing, 'speech_end', endpointAt - lastHold)
        markVoiceTiming(timing, 'endpoint', endpointAt)
        const active = stream
        close()

        if (!active) {
          timing.stt = 'batch'

          return null
        }

        const transcript = await active.finish(undefined, sent)
        timing.stt = transcript === null ? 'batch' : 'stream'

        return transcript
      },
      cancel: () => {
        stream?.cancel()
        stream = null
        close()
        release()
      },
      release
    }
  }

  return {
    beginTake,
    currentMic: () => mic,
    ensureMic,
    liveTranscript,
    probeStreaming,
    releaseMic,
    reopenMic,
    setMicEnabled
  }
}

export interface TranscribeTakeOptions {
  audio: Blob
  conversation: { owner: ResolvedOwner; warmup: Promise<void> }
  /** The clip's words, already transcribed. */
  heard?: string
  listener: ConversationListener
  live: () => boolean
  onTranscribeAudio?: (audio: Blob, owner?: ResolvedOwner, handsFree?: boolean) => Promise<string>
  /** The user ended this take by hand (the button, Mute): it is transcribed even when no speech is heard. */
  sent?: boolean
  take: ListenTake | null
  timing: { mark: (name: 'stt_final') => void }
}

/** A take's transcript: the live-STT final when it streamed, else the recorded clip through batch
 *  STT; null = the conversation ended meanwhile. The take's live words stay on screen: the caller
 *  releases them (`take.release()`) once the turn is filed or dropped, so they never vanish before
 *  the bubble that replaces them, and an old take never clears a newer one's words. */
export async function transcribeListenTake({
  audio,
  conversation,
  heard,
  listener,
  live,
  onTranscribeAudio,
  sent = false,
  take,
  timing
}: TranscribeTakeOptions): Promise<null | string> {
  let transcript = heard ?? (take ? await take.finish(sent) : null)

  if (transcript === null) {
    // Readiness first: let the listening-start warm-up settle before
    // handing the clip to transcription (#105955) — a cold model load
    // must not run inside the transcription request's decode budget.
    // syncSttLease never rejects.
    await conversation.warmup

    if (!live() || !onTranscribeAudio) {
      return null
    }

    transcript = await onTranscribeAudio(audio, conversation.owner, !sent)
  }

  timing.mark('stt_final')

  return live() ? transcript.trim() : null
}
