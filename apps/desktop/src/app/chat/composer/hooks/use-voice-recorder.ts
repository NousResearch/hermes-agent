import { randomUuid } from '@hermes/shared'
import { useEffect, useRef, useState } from 'react'

import { type ResolvedOwner, resolveOwnerNow } from '@/hermes'
import { useI18n } from '@/i18n'
import { downloadBlob } from '@/lib/download'
import { syncSttLease, VOICE_INPUT_LEASE } from '@/lib/stt-lease'
import { fetchVoiceClientConfigFor } from '@/lib/voice-client-direct'
import { type DictationStreamSession, openDictationStream } from '@/lib/voice-stream'
import { recordFeatureUse } from '@/store/desktop-metrics'
import { notify, notifyError } from '@/store/notifications'

import type { ComposerTarget } from '../focus'
import { useComposerScope } from '../scope'
import type { VoiceActivityState, VoiceStatus } from '../types'

import { useMicRecorder } from './use-mic-recorder'

/**
 * A take kept after a failed transcription belongs to the window, not to the
 * recorder instance that captured it: opening Settings unmounts the chat bar.
 * Its retry, and the words it yields, go to whichever recorder of the same
 * composer target is mounted when they are needed.
 */
interface TakeHandler {
  insert: (text: string) => void
  retry: (audio: Blob, owner: ResolvedOwner) => Promise<void>
}

const takeHandlers = new Map<ComposerTarget, TakeHandler>()

const TAKE_EXTENSIONS: Record<string, string> = { 'audio/mp4': 'm4a', 'audio/ogg': 'ogg', 'audio/wav': 'wav' }

function takeFilename(audio: Blob): string {
  const stamp = new Date().toISOString().slice(0, 19).replace(/[:T]/g, '-')
  const type = audio.type.split(';')[0].trim().toLowerCase()

  return `hermes-dictation-${stamp}.${TAKE_EXTENSIONS[type] ?? 'webm'}`
}

interface VoiceRecorderOptions {
  maxRecordingSeconds: number
  onTranscribeAudio?: (audio: Blob, owner?: ResolvedOwner) => Promise<string>
  focusInput: () => void
  onTranscript: (text: string) => void
  /** Stop-and-send: the settled transcript goes straight out as the turn (empty text sends the
   *  draft the user already typed). */
  onTranscriptAndSend?: (text: string) => void
}

/**
 * One dictation, from mic-open to the settled transcript. Its owner is
 * resolved once at mic-open and used for the warm-up, the transcription and
 * the release, so a gateway/profile switch mid-recording cannot split them
 * across backends. `warmup` settles when that mic-open warm-up settled.
 */
interface Dictation {
  owner: ResolvedOwner
  warmup: Promise<void>
  /** Live STT session (stt.streaming): resolves to null when the host has no live wire. */
  live?: () => Promise<DictationStreamSession | null>
}

export function useVoiceRecorder({
  maxRecordingSeconds,
  onTranscribeAudio,
  focusInput,
  onTranscript,
  onTranscriptAndSend
}: VoiceRecorderOptions) {
  const { t } = useI18n()
  const voiceCopy = t.notifications.voice
  const { handle, levelStore, recording } = useMicRecorder(voiceCopy)
  // The scope's session owner (a Bot tile's own connection + profile); the
  // main composer leaves it unset and the ambient scope fills it at mic-open.
  const { connectionId: ownerConnectionId, profile: ownerProfile, target } = useComposerScope()
  const takeKey: ComposerTarget = target ?? 'main'
  const ownerRef = useRef({ connectionId: ownerConnectionId, profile: ownerProfile })
  ownerRef.current = { connectionId: ownerConnectionId, profile: ownerProfile }
  const [voiceStatus, setVoiceStatus] = useState<VoiceStatus>('idle')
  const [elapsedSeconds, setElapsedSeconds] = useState(0)
  const [partial, setPartial] = useState('')
  const startedAtRef = useRef(0)
  const intervalRef = useRef<number | null>(null)
  const timeoutRef = useRef<number | null>(null)
  // The live dictation. stop() awaits its warm-up before transcribing (a cold
  // model load must not run inside the transcription request's decode
  // budget, #105955) and checks it is still the live one after every await:
  // unmount clears it, so a warm-up or transcript settling afterwards cannot
  // transcribe, insert text or move focus.
  const dictationRef = useRef<Dictation | null>(null)

  const clearTimers = () => {
    if (intervalRef.current) {
      window.clearInterval(intervalRef.current)
      intervalRef.current = null
    }

    if (timeoutRef.current) {
      window.clearTimeout(timeoutRef.current)
      timeoutRef.current = null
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
      }
    },
    []
  )

  const stop = async (andSend = false) => {
    clearTimers()
    const dictation = dictationRef.current
    const result = await handle.stop()
    const live = () => dictation !== null && dictationRef.current === dictation
    // An empty take never reaches the draft: `insertText('')` appends a stray newline in BOTH
    // composers. Stop-and-send is the one path that still acts on an empty transcript (it sends
    // whatever the person already typed); plain stop just closes silently.
    const settle = (text: string) => {
      if (andSend) {
        onTranscriptAndSend?.(text)

        return
      }

      if (text.trim()) {
        onTranscript(text)
      }
    }

    if (!dictation || !live()) {
      return // unmounted (or never started) while the recorder stopped
    }

    if (!result || !onTranscribeAudio) {
      settle('')
      finish(dictation)
      setVoiceStatus('idle')

      return
    }

    setVoiceStatus('transcribing')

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

      if (!transcript) {
        notify({ kind: 'warning', title: voiceCopy.noSpeechDetected, message: voiceCopy.tryRecordingAgain })
      }

      settle(transcript)
    } catch (error) {
      // Kept even when this composer is gone by now: the notice is an offer,
      // and the words are recoverable from any composer of this target.
      keepFailedTake(error, result.audio, dictation.owner)
    } finally {
      if (live()) {
        finish(dictation)
        setVoiceStatus('idle')
        focusInput()
      }
    }
  }

  // A take's words exist nowhere else until it transcribes, and a long take
  // cannot be spoken again. A failed transcription (provider busy, timeout,
  // dropped link) keeps the recording behind a notice that survives chat
  // switches: retry on the same audio, or save the file itself.
  const keepFailedTake = (error: unknown, audio: Blob, owner: ResolvedOwner) => {
    const retry = () => {
      const handler = takeHandlers.get(takeKey)

      if (handler) {
        void handler.retry(audio, owner)
      } else {
        keepFailedTake(error, audio, owner) // no composer of this target is mounted (Settings open)
      }
    }

    notifyError(error, voiceCopy.transcriptionFailed, {
      action: { label: voiceCopy.retryTranscription, onClick: retry },
      id: `dictation-take-${randomUuid()}`,
      persistent: true,
      secondaryAction: { label: voiceCopy.saveRecording, onClick: () => downloadBlob(audio, takeFilename(audio)) }
    })
  }

  const retryTake = async (audio: Blob, owner: ResolvedOwner) => {
    if (!onTranscribeAudio) {
      keepFailedTake(new Error(voiceCopy.transcriptionUnavailable), audio, owner)

      return
    }

    // A dictation started since owns the mic state; the retry runs beside it.
    const ownsStatus = dictationRef.current === null

    if (ownsStatus) {
      setVoiceStatus('transcribing')
    }

    await syncSttLease(VOICE_INPUT_LEASE, true, owner)

    try {
      const transcript = (await onTranscribeAudio(audio, owner)).trim()
      const handler = takeHandlers.get(takeKey)

      if (!transcript) {
        notify({ kind: 'warning', title: voiceCopy.noSpeechDetected, message: voiceCopy.tryRecordingAgain })
      } else if (handler) {
        handler.insert(transcript)
      } else {
        keepFailedTake(new Error(voiceCopy.transcriptionFailed), audio, owner)
      }
    } catch (error) {
      keepFailedTake(error, audio, owner)
    } finally {
      void syncSttLease(VOICE_INPUT_LEASE, false, owner)

      if (ownsStatus && dictationRef.current === null) {
        setVoiceStatus('idle')
        focusInput()
      }
    }
  }

  // The handler a kept take reaches: this render's insert and retry, registered
  // for as long as this recorder is the mounted one for its composer target.
  const latestTakeHandler = useRef<TakeHandler>({ insert: onTranscript, retry: retryTake })
  latestTakeHandler.current = { insert: onTranscript, retry: retryTake }

  useEffect(() => {
    const handler: TakeHandler = {
      insert: text => latestTakeHandler.current.insert(text),
      retry: (audio, owner) => latestTakeHandler.current.retry(audio, owner)
    }

    takeHandlers.set(takeKey, handler)

    return () => {
      if (takeHandlers.get(takeKey) === handler) {
        takeHandlers.delete(takeKey)
      }
    }
  }, [takeKey])

  // The live session's final text, or null to transcribe the recorded blob instead (no session,
  // socket failure, or an empty result over a take the recorder kept).
  const liveTranscript = async (dictation: Dictation): Promise<null | string> => {
    const session = await dictation.live?.()

    if (!session) {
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
    setPartial('')
    void dictation.live?.().then(session => session?.cancel())
    void syncSttLease(VOICE_INPUT_LEASE, false, dictation.owner)
  }

  const start = async () => {
    if (!onTranscribeAudio) {
      notify({ kind: 'warning', title: voiceCopy.unavailable, message: voiceCopy.transcriptionUnavailable })

      return
    }

    if (dictationRef.current) {
      return
    }

    const owner = resolveOwnerNow(ownerRef.current)
    let dictation: Dictation
    const stream = liveStream(owner, () => dictationRef.current === dictation)
    dictation = { live: stream.session, owner, warmup: Promise.resolve() }
    dictationRef.current = dictation

    try {
      await handle.start({
        onError: error => notifyError(error, voiceCopy.recordingFailed),
        onPcm: stream.push,
        onPcmRate: stream.open
      })

      if (dictationRef.current !== dictation) {
        return
      }

      // The mic is open, so a transcript is coming: warm the backend's STT
      // engine now so a cold local model loads while the user is still
      // speaking instead of inside the transcription timeout (#105955).
      // Fire-and-forget for the MIC UX — but keep the promise: stop() awaits
      // it as the readiness barrier before transcription (see above).
      dictation.warmup = syncSttLease(VOICE_INPUT_LEASE, true, owner)
      startedAtRef.current = Date.now()
      setPartial('')
      setElapsedSeconds(0)
      setVoiceStatus('recording')
      recordFeatureUse('voice_dictation')
      intervalRef.current = window.setInterval(() => setElapsedSeconds((Date.now() - startedAtRef.current) / 1000), 250)
      const cap = Math.max(1, Math.min(Math.trunc(maxRecordingSeconds), 600))
      timeoutRef.current = window.setTimeout(() => void stop(), cap * 1000)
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
    let buffered: ArrayBuffer[] = []
    let opening: Promise<DictationStreamSession | null> | null = null

    const onPartial = (text: string) => {
      if (isActive()) {
        setPartial(text)
      }
    }

    const open = (sampleRate: number) => {
      opening = (async () => {
        const config = await fetchVoiceClientConfigFor(owner).catch(() => null)
        const opened = config?.stt.streaming ? await openDictationStream(owner, sampleRate, onPartial) : null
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
      }
    }

    return { open, push, session: () => opening ?? Promise.resolve(null) }
  }

  // Dismiss a take without transcribing it (the strip's × and Esc). The mic closes, the audio is
  // discarded, and the STT lease is released exactly as a normal finish would.
  const cancel = () => {
    clearTimers()
    const dictation = dictationRef.current
    dictationRef.current = null
    setPartial('')
    setVoiceStatus('idle')
    // Synchronous teardown: the next dictation must not race the old MediaRecorder's onstop
    // ("Capture already started" AbortError on a quick re-click).
    handle.cancel()

    if (dictation) {
      void dictation.live?.().then(session => session?.cancel())
      void syncSttLease(VOICE_INPUT_LEASE, false, dictation.owner)
    }
  }

  const dictate = () => {
    if (recording) {
      void stop()
    } else if (voiceStatus === 'idle') {
      void start()
    }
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

  return { cancel, dictate, stopAndSend, voiceActivityState, voiceStatus }
}
