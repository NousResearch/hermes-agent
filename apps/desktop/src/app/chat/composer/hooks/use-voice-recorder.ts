import { useCallback, useEffect, useRef, useState } from 'react'

import { hermesApiAs } from '@/api/client'
import { type ResolvedOwner, resolveOwnerNow } from '@/hermes'
import { useI18n } from '@/i18n'
import { readOwnerSttGate } from '@/lib/stt-gate'
import { syncSttLease, VOICE_INPUT_LEASE } from '@/lib/stt-lease'
import { fetchVoiceClientConfigFor } from '@/lib/voice-client-direct'
import { stopVoicePlayback } from '@/lib/voice-playback'
import { type DictationStreamSession, openDictationStream } from '@/lib/voice-stream'
import { recordFeatureUse } from '@/store/desktop-metrics'
import { notify, notifyError } from '@/store/notifications'
import { countDictation } from '@/store/voice-owner'
import { $voicePlayback } from '@/store/voice-playback'
import { knownVoiceMaxRecordingSeconds, rememberVoiceMaxRecordingSeconds } from '@/store/voice-prefs'

import { useComposerScope } from '../scope'
import type { VoiceActivityState, VoiceStatus } from '../types'

import { useMicRecorder } from './use-mic-recorder'

interface VoiceRecorderOptions {
  onDictationChange?: (active: boolean) => void
  onTranscribeAudio?: (audio: Blob, owner?: ResolvedOwner) => Promise<string>
  focusInput: () => void
  onTranscript: (text: string) => void
  /** Stop-and-send: the settled transcript goes straight out as the turn (empty text sends the
   *  draft the user already typed). */
  onTranscriptAndSend?: (text: string) => void
  /** Session owner for a surface outside every composer scope (a plugin's room bound to its own
   *  connection and profile); a composer leaves it unset and its scope supplies the owner. */
  owner?: { connectionId: null | string; profile: null | string }
}

/**
 * One dictation, from mic-open to the settled transcript. Its owner is
 * resolved once at mic-open and used for the warm-up, the transcription and
 * the release, so a gateway/profile switch mid-recording cannot split them
 * across backends. `warmup` settles when that mic-open warm-up settled.
 */
export interface DictationDestination {
  /** Whether stop-and-send may submit this take. Custom destinations default to
   *  `false` (fail-closed) so plugin takes never submit speech or an existing draft. */
  allowSend?: boolean
  onTranscript: (text: string) => void
  onTranscriptAndSend?: (text: string) => void
  focusInput: () => void
  onState?: (status: VoiceStatus) => void
}

interface Dictation {
  destination: DictationDestination
  opening?: Promise<void>
  stopping?: Promise<void>
  owner: ResolvedOwner
  warmup: Promise<void>
  /** Live STT session (stt.streaming): resolves to null when the host has no live wire. */
  live?: () => Promise<DictationStreamSession | null>
  /** False once audio captured before the live session opened overflowed its buffer: the live
   *  text misses those words, so the recorded clip is transcribed instead. */
  liveComplete?: () => boolean
}

export function useVoiceRecorder({
  onDictationChange,
  onTranscribeAudio,
  focusInput,
  onTranscript,
  onTranscriptAndSend,
  owner
}: VoiceRecorderOptions) {
  const { t } = useI18n()
  const voiceCopy = t.notifications.voice
  const { handle, levelStore, recording } = useMicRecorder(voiceCopy)
  // The scope's session owner (a Bot tile's own connection + profile); the
  // main composer leaves it unset and the ambient scope fills it at mic-open.
  const scope = useComposerScope()
  const { connectionId: ownerConnectionId, profile: ownerProfile } = owner ?? scope
  const ownerRef = useRef({ connectionId: ownerConnectionId, profile: ownerProfile })
  ownerRef.current = { connectionId: ownerConnectionId, profile: ownerProfile }
  // Transcribing takes a while and ordinary composer takes survive mid-recording re-renders
  // (reply ended, file added, fresh-draft handoff), so the default destination reads the
  // current render's callbacks while custom plugin destinations stay latched.
  const defaultCallbacksRef = useRef({ focusInput, onTranscript, onTranscriptAndSend })
  defaultCallbacksRef.current = { focusInput, onTranscript, onTranscriptAndSend }
  const [voiceStatus, setVoiceStatus] = useState<VoiceStatus>('idle')
  const [elapsedSeconds, setElapsedSeconds] = useState(0)
  const [partial, setPartial] = useState('')
  const startedAtRef = useRef(0)
  const intervalRef = useRef<number | null>(null)
  // performance.now() when the take hits its cap; null = no cap.
  const deadlineRef = useRef<number | null>(null)
  // The live dictation. stop() awaits its warm-up before transcribing (a cold
  // model load must not run inside the transcription request's decode
  // budget, #105955) and checks it is still the live one after every await:
  // unmount clears it, so a warm-up or transcript settling afterwards cannot
  // transcribe, insert text or move focus.
  const dictationRef = useRef<Dictation | null>(null)
  // A permission prompt owns the mic before the UI can report recording.
  const hasDictation = useCallback(() => dictationRef.current !== null, [])

  // A take still open at unmount never reaches `finish`. Declared before the cleanup that drops it.
  useEffect(
    () => () => {
      if (dictationRef.current) {
        countDictation(-1)
      }
    },
    []
  )

  const clearTimers = () => {
    if (intervalRef.current) {
      window.clearInterval(intervalRef.current)
      intervalRef.current = null
    }

    deadlineRef.current = null
  }

  // One 250 ms tick drives the elapsed readout and the cap. Comparing a
  // deadline on the tick has no setTimeout ceiling (2^31 ms), so a cap of
  // days stays that long, and the monotonic clock ignores wall-clock jumps.
  const tick = () => {
    const now = performance.now()

    setElapsedSeconds((now - startedAtRef.current) / 1000)

    if (deadlineRef.current !== null && now >= deadlineRef.current) {
      void stop()
    }
  }

  useEffect(
    () => () => {
      clearTimers()
      const dictation = dictationRef.current
      dictationRef.current = null

      if (dictation) {
        void syncSttLease(VOICE_INPUT_LEASE, false, dictation.owner)
        void dictation.live?.().then(session => session?.cancel())
        dictation.destination.onState?.('idle')
      }
    },
    []
  )

  const stop = (andSend = false, quiet = false): Promise<void> => {
    const dictation = dictationRef.current

    if (!dictation) {
      return Promise.resolve()
    }

    dictation.stopping ??= stopTake(dictation, andSend, quiet)

    return dictation.stopping
  }

  // `quiet`: a take turned off for another reason (a call starting) says nothing about silence.
  const stopTake = async (dictation: Dictation, andSend: boolean, quiet: boolean) => {
    const live = () => dictationRef.current === dictation

    if (dictation.opening) {
      await dictation.opening.catch(() => undefined) // start reports the failure and retires the take
      if (!live()) {
        return
      }
    }

    clearTimers()
    const result = await handle.stop()
    // An empty take never reaches the draft: `insertText('')` appends a stray newline in BOTH
    // composers. Stop-and-send is the one path that still acts on an empty transcript (it sends
    // whatever the person already typed) — only when the latched destination explicitly permits
    // submission. A non-submitting destination (e.g. a plugin field) keeps non-empty speech for
    // itself and ignores empty speech so an existing composer draft is never submitted.
    const settle = (text: string) => {
      if (andSend) {
        if (dictation.destination.allowSend) {
          dictation.destination.onTranscriptAndSend?.(text)

          return
        }

        if (text.trim()) {
          dictation.destination.onTranscript(text)
        }

        return
      }

      if (text.trim()) {
        dictation.destination.onTranscript(text)
      }
    }

    if (!live()) {
      return
    }

    if (!result || !onTranscribeAudio) {
      settle('')
      finish(dictation)
      setVoiceStatus('idle')

      return
    }

    setVoiceStatus('transcribing')
    dictation.destination.onState?.('transcribing')

    try {
      // Readiness first: let the mic-open warm-up settle before handing the
      // clip to transcription, so a cold model load no longer runs inside the
      // transcription request's timeout (#105955). syncSttLease never rejects,
      // and its budget is the lease request's own 180 s timeout.
      await dictation.warmup

      if (!live()) {
        return
      }

      const transcript =
        (await liveTranscript(dictation)) ?? (await onTranscribeAudio(result.audio, dictation.owner)).trim()

      if (!live()) {
        return
      }

      if (!transcript && !quiet) {
        notify({ kind: 'warning', durationMs: 0, title: voiceCopy.noSpeechDetected, message: voiceCopy.tryRecordingAgain })
      }

      settle(transcript)
    } catch (error) {
      if (live()) {
        notifyError(error, voiceCopy.transcriptionFailed, { durationMs: 0 })
      }
    } finally {
      if (live()) {
        finish(dictation)
        setVoiceStatus('idle')
        dictation.destination.focusInput()
      }
    }
  }

  // The live session's final text, or null to transcribe the recorded blob instead (no session,
  // socket failure, or an empty result over a take the recorder kept).
  const liveTranscript = async (dictation: Dictation): Promise<null | string> => {
    const session = await dictation.live?.()

    if (!session || dictation.liveComplete?.() === false) {
      return null
    }

    try {
      return (await session.stop()) || null
    } catch {
      return null
    }
  }

  // The transcript settled (or failed): this dictation no longer needs the
  // engine held. Released to the owner that acquired it. The backend keeps the
  // shared model resident regardless.
  const finish = (dictation: Dictation) => {
    dictationRef.current = null
    countDictation(-1)
    onDictationChange?.(false)
    setPartial('')
    void dictation.live?.().then(session => session?.cancel())
    void syncSttLease(VOICE_INPUT_LEASE, false, dictation.owner)
    dictation.destination.onState?.('idle')
  }

  const start = async (
    destination: DictationDestination = {
      allowSend: true,
      focusInput: () => defaultCallbacksRef.current.focusInput(),
      onTranscript: text => defaultCallbacksRef.current.onTranscript(text),
      onTranscriptAndSend: text => defaultCallbacksRef.current.onTranscriptAndSend?.(text)
    }
  ) => {
    if (!onTranscribeAudio) {
      notify({ kind: 'warning', title: voiceCopy.unavailable, message: voiceCopy.transcriptionUnavailable })
      destination.onState?.('idle')

      return
    }

    if (dictationRef.current) {
      destination.onState?.('idle')

      return
    }

    const owner = resolveOwnerNow(ownerRef.current)
    let dictation: Dictation
    const stream = liveStream(owner, () => dictationRef.current === dictation)
    dictation = { destination, live: stream.session, liveComplete: stream.complete, owner, warmup: Promise.resolve() }
    dictationRef.current = dictation
    countDictation(1)
    onDictationChange?.(true)

    // In this same press: a reply read aloud, or waiting for the browser's tap, must not talk over
    // the dictation (the mic would write it down).
    if ($voicePlayback.get().source === 'read-aloud') {
      stopVoicePlayback()
    }

    try {
      const ownerCap = readOwnerCap(owner)

      dictation.opening = handle.start({
        // useMicRecorder already closed the mic: return to idle like a failed start, or an
        // uncapped take would sit in `recording` with no way to stop or restart it.
        onError: error => {
          if (dictationRef.current === dictation) {
            clearTimers()
            finish(dictation)
            setVoiceStatus('idle')
          }

          notifyError(error, voiceCopy.recordingFailed, { durationMs: 0 })
        },
        // The OS ended the capture (device switch, another app took the mic): settle what was heard.
        onCaptureEnded: () => void stop(),
        onPcm: stream.push,
        onPcmRate: stream.open
      })
      await dictation.opening
      dictation.opening = undefined

      if (dictationRef.current !== dictation) {
        return
      }

      // The mic is open, so a transcript is coming: warm the backend's STT
      // engine now so a cold local model loads while the user is still
      // speaking instead of inside the transcription timeout (#105955).
      // Fire-and-forget for the MIC UX — but keep the promise: stop() awaits
      // it as the readiness barrier before transcription (see above).
      dictation.warmup = syncSttLease(VOICE_INPUT_LEASE, true, owner)
      startedAtRef.current = performance.now()
      setPartial('')
      setElapsedSeconds(0)
      setVoiceStatus('recording')
      destination.onState?.('recording')
      recordFeatureUse('voice_dictation')

      // `0` = no cap: the take runs until the user stops it, as in the CLI and TUI.
      const applyCap = (seconds: number) => {
        deadlineRef.current = seconds > 0 ? startedAtRef.current + Math.max(1, Math.trunc(seconds)) * 1000 : null
      }

      // The owner's last known cap until its config answers; the cap still
      // counts from mic-open, and stop() clears the tick, so a late answer
      // only retargets a take that is still running.
      applyCap(knownVoiceMaxRecordingSeconds(owner))
      intervalRef.current = window.setInterval(tick, 250)
      void ownerCap.then(seconds => {
        if (seconds !== null && dictationRef.current === dictation && intervalRef.current) {
          applyCap(seconds)
        }
      })
    } catch (error) {
      if (dictationRef.current !== dictation) {
        return
      }

      finish(dictation)
      setVoiceStatus('idle')
      notifyError(error, voiceCopy.recordingFailed)
    }
  }

  // Live dictation plumbing for one take: chunks captured before the socket opens are buffered
  // (bounded) and flushed, so the first words reach the provider too. `session()` is null when the
  // host has no live wire, or when the meter never reported a rate (no PCM tap this take).
  const liveStream = (owner: ResolvedOwner, isActive: () => boolean) => {
    let session: DictationStreamSession | null = null
    let settled = false
    let overflowed = false
    let buffered: ArrayBuffer[] = []
    let opening: Promise<DictationStreamSession | null> | null = null

    const onPartial = (text: string) => {
      if (isActive()) {
        setPartial(text)
      }
    }

    const open = (sampleRate: number) => {
      opening = (async () => {
        // The same per-agent gate as every transcription: audio streams to the provider only when
        // this agent's speech-to-text is on now. Closed, the clip's own transcription refuses.
        const [config, gate] = await Promise.all([
          fetchVoiceClientConfigFor(owner).catch(() => null),
          readOwnerSttGate(owner)
        ])
        // No live wire: the host's re-transcribe preview still shows the words (the clip stays the text).
        const stt = gate === 'on' ? config?.stt : undefined
        const opened =
          stt?.streaming || stt?.preview
            ? await openDictationStream(owner, sampleRate, onPartial, 'dictation', !stt.streaming)
            : null
        for (const chunk of opened ? buffered : []) {
          opened!.pushAudio(chunk)
        }

        buffered = []
        settled = true
        session = opened

        return opened
      })()
    }

    const push = (chunk: ArrayBuffer) => {
      if (session) {
        session.pushAudio(chunk)
      } else if (!settled && buffered.length < 64) {
        buffered.push(chunk)
      } else if (!settled) {
        overflowed = true
      }
    }

    return { complete: () => !overflowed, open, push, session: () => opening ?? Promise.resolve(null) }
  }

  // Dismiss a take without transcribing it (the strip's × and Esc). The mic closes, the audio is
  // discarded, and the STT lease is released exactly as a normal finish would.
  const cancel = () => {
    clearTimers()
    const dictation = dictationRef.current
    setVoiceStatus('idle')
    // Synchronous teardown: the next dictation must not race the old MediaRecorder's onstop
    // ("Capture already started" AbortError on a quick re-click).
    handle.cancel()

    if (dictation) {
      finish(dictation)
    }
  }

  // Dictation is one on/off switch: on streams the words in, off leaves the transcript in the draft.
  const dictate = () => {
    if (recording) {
      void stop()
    } else if (voiceStatus === 'idle') {
      void start()
    }
  }

  /** Turn dictation off for a hand-off (a call starting): resolves once the mic is released and the
   *  take's transcript is in the draft, or at once when nothing is being dictated. Never sends. */
  const finishDictation = (superseded = false): Promise<void> => {
    // A different composer already owns voice. Retire a pending open now, before
    // it can publish `recording` and reclaim the mic. An open take still goes
    // to its original draft, as does a same-composer handoff to Talk.
    if (superseded && dictationRef.current?.opening) {
      cancel()

      return Promise.resolve()
    }

    return stop(false, true)
  }

  const stopAndSend = () => {
    if (voiceStatus === 'recording') {
      void stop(true)
    }
  }

  const voiceActivityState: VoiceActivityState = {
    elapsedSeconds,
    levelStore,
    partial,
    status: voiceStatus
  }

  return { cancel, dictate, finishDictation, hasDictation, start, stop, stopAndSend, voiceActivityState, voiceStatus }
}

/** The dictation owner's cap. Bot tiles can outlive foreground profile changes, so it comes from
 *  the same pinned owner as STT, read alongside the mic: a slow or unreachable backend must not
 *  delay or block the take. null when the read fails (the take keeps the last known cap). */
async function readOwnerCap(owner: ResolvedOwner): Promise<null | number> {
  try {
    return rememberVoiceMaxRecordingSeconds(
      owner,
      await hermesApiAs<Record<string, unknown>>(owner, { path: '/api/config' })
    )
  } catch {
    return null
  }
}
