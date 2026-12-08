import { useEffect, useRef, useState } from 'react'

import { type ResolvedOwner, resolveOwnerNow } from '@/hermes'
import { useI18n } from '@/i18n'
import { syncSttLease, VOICE_INPUT_LEASE } from '@/lib/stt-lease'
import { fetchVoiceClientConfigFor } from '@/lib/voice-client-direct'
import { type DictationStreamSession, openDictationStream } from '@/lib/voice-stream'
import { recordFeatureUse } from '@/store/desktop-metrics'
import { notify, notifyError } from '@/store/notifications'

import { useComposerScope } from '../scope'
import type { VoiceActivityState, VoiceStatus } from '../types'

import { type MicRecording, useMicRecorder } from './use-mic-recorder'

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
  /** Take order. Transcripts reach the draft in this order even when a later,
   *  shorter take finishes decoding first. */
  id: number
  owner: ResolvedOwner
  warmup: Promise<void>
  /** Stop-and-send was pressed: this take's text is a turn, not draft text. */
  andSend?: boolean
  /** Live STT session (stt.streaming): resolves to null when the host has no live wire. */
  live?: () => Promise<DictationStreamSession | null>
}

function sameOwner(a: ResolvedOwner, b: ResolvedOwner): boolean {
  return (a.connectionId ?? null) === (b.connectionId ?? null) && (a.profile ?? null) === (b.profile ?? null)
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
  const { handle, levelStore } = useMicRecorder(voiceCopy)
  // The scope's session owner (a Bot tile's own connection + profile); the
  // main composer leaves it unset and the ambient scope fills it at mic-open.
  const { connectionId: ownerConnectionId, profile: ownerProfile } = useComposerScope()
  const ownerRef = useRef({ connectionId: ownerConnectionId, profile: ownerProfile })
  ownerRef.current = { connectionId: ownerConnectionId, profile: ownerProfile }
  const [voiceStatus, setVoiceStatus] = useState<VoiceStatus>('idle')
  const [elapsedSeconds, setElapsedSeconds] = useState(0)
  const [partial, setPartial] = useState('')
  const startedAtRef = useRef(0)
  const intervalRef = useRef<number | null>(null)
  const timeoutRef = useRef<number | null>(null)
  // Every take this hook still owns: the one holding the microphone (at most
  // one, see `micOpenRef`) plus every one still decoding. The microphone is
  // released the moment the user stops, so a take still in flight must not
  // block the next one — dictating a second thought while the first
  // transcribes is the point, and only the MIC state may refuse a start.
  const takesRef = useRef(new Map<number, Dictation>())
  // Which take owns the preview text on screen. A take paints the preview only
  // while it owns it, so a late partial from a finished take can never land in
  // the next take's preview, and committing a transcript clears the preview at
  // the moment its words move into the composer.
  const partialTakeRef = useRef<number | null>(null)
  // The take whose microphone is open. Set before `handle.start()` and cleared
  // only once `handle.stop()` has resolved, so a fast double-press can never
  // open a second recorder on top of the first.
  const micOpenRef = useRef<Dictation | null>(null)
  const stoppingRef = useRef(false)
  const nextIdRef = useRef(1)
  // Insertion is ordered by take id: `nextToInsertRef` is the next take whose
  // text may go into the draft, and `readyRef` holds takes that settled early.
  const nextToInsertRef = useRef(1)
  const readyRef = useRef(new Map<number, string | null>())
  // Takes whose text went out as a turn (stop-and-send). The ordered inserter
  // must skip them when their turn comes rather than insert them as draft text.
  const sentRef = useRef(new Set<number>())
  const unmountedRef = useRef(false)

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

  // Status is derived from what is actually live, never from one take:
  // 'recording' while the mic is open, 'transcribing' while any take is still
  // settling, 'idle' once everything landed.
  const syncStatus = () => {
    if (unmountedRef.current) {
      return
    }

    setVoiceStatus(micOpenRef.current ? 'recording' : takesRef.current.size > 0 ? 'transcribing' : 'idle')
  }

  const alive = (dictation: Dictation) => !unmountedRef.current && takesRef.current.has(dictation.id)

  useEffect(
    () => () => {
      unmountedRef.current = true
      clearTimers()
      micOpenRef.current = null
      partialTakeRef.current = null
      const takes = [...takesRef.current.values()]
      takesRef.current.clear()
      readyRef.current.clear()
      sentRef.current.clear()
      const owners = new Map<string, ResolvedOwner>()

      for (const dictation of takes) {
        owners.set(`${dictation.owner.connectionId ?? ''}::${dictation.owner.profile ?? ''}`, dictation.owner)
        void dictation.live?.().then(session => session?.cancel())
      }

      for (const owner of owners.values()) {
        void syncSttLease(VOICE_INPUT_LEASE, false, owner)
      }
    },
    []
  )

  // The engine is held for as long as any take of `owner` needs it and
  // released once the last one settles. Released to the owner that acquired
  // it; the backend keeps the shared model resident regardless.
  const releaseIfNoTakeFor = (owner: ResolvedOwner) => {
    for (const dictation of takesRef.current.values()) {
      if (sameOwner(dictation.owner, owner)) {
        return
      }
    }

    void syncSttLease(VOICE_INPUT_LEASE, false, owner)
  }

  // Transcripts land in TAKE order. A second, shorter take can decode before
  // the first, and inserting whatever finished first would put the second
  // thought above the first; takes that settle early wait their turn here.
  // An empty transcript is held as `null`: it never reaches the draft, because
  // `insertText('')` appends a stray newline in both composers.
  const queueInsert = (dictation: Dictation, transcript: string | null) => {
    if (unmountedRef.current) {
      return
    }

    readyRef.current.set(dictation.id, transcript)

    while (readyRef.current.has(nextToInsertRef.current)) {
      const id = nextToInsertRef.current
      const settled = readyRef.current.get(id) ?? null
      readyRef.current.delete(id)
      nextToInsertRef.current = id + 1

      if (sentRef.current.delete(id)) {
        continue // already went out as a turn
      }

      if (settled) {
        onTranscript(settled)
      }
    }
  }

  // This take is done: transcribed, silent, failed, cancelled, or abandoned.
  // Drop it, hand its text to the ordered inserter (or straight to the sender
  // for stop-and-send), and release the engine only when no take of that owner
  // is left.
  const settle = (dictation: Dictation, transcript: string | null, andSend = dictation.andSend === true) => {
    takesRef.current.delete(dictation.id)
    void dictation.live?.().then(session => session?.cancel())

    // The words are in the composer now, so the preview goes blank with them; a
    // newer take may already own the preview, in which case it keeps its text.
    if (partialTakeRef.current === dictation.id) {
      partialTakeRef.current = null
      setPartial('')
    }

    if (andSend) {
      // Stop-and-send is immediate: it never waits behind an older clip, and an
      // empty take still sends whatever the person already typed.
      sentRef.current.add(dictation.id)
      readyRef.current.delete(dictation.id)
      onTranscriptAndSend?.(transcript ?? '')
    } else {
      queueInsert(dictation, transcript)
    }

    releaseIfNoTakeFor(dictation.owner)
    syncStatus()
  }

  const stop = async (andSend = false) => {
    const dictation = micOpenRef.current

    if (!dictation || stoppingRef.current) {
      return
    }

    if (andSend) {
      dictation.andSend = true
    }

    stoppingRef.current = true
    clearTimers()

    let result: MicRecording | null

    try {
      result = await handle.stop()
    } catch (error) {
      stoppingRef.current = false

      if (micOpenRef.current === dictation) {
        micOpenRef.current = null
      }

      if (alive(dictation)) {
        notifyError(error, voiceCopy.recordingFailed)
        settle(dictation, null, false)
      }

      return
    }

    stoppingRef.current = false

    if (micOpenRef.current === dictation) {
      micOpenRef.current = null
    }

    syncStatus()

    if (!alive(dictation)) {
      return // unmounted while the recorder stopped
    }

    if (!result || !onTranscribeAudio) {
      settle(dictation, null)

      return
    }

    try {
      // Readiness first: let the mic-open warm-up settle before handing the
      // clip to transcription, so a cold model load no longer runs inside the
      // transcription request's timeout (#105955). syncSttLease never rejects,
      // and its budget is the lease request's own 180 s timeout.
      await dictation.warmup

      if (!alive(dictation)) {
        return
      }

      const transcript =
        (await liveTranscript(dictation)) ?? (await onTranscribeAudio(result.audio, dictation.owner)).trim()

      if (!alive(dictation)) {
        return
      }

      if (!transcript) {
        notify({ kind: 'warning', title: voiceCopy.noSpeechDetected, message: voiceCopy.tryRecordingAgain })
      }

      settle(dictation, transcript || null)
    } catch (error) {
      if (alive(dictation)) {
        notifyError(error, voiceCopy.transcriptionFailed)
        settle(dictation, null)
      }
    } finally {
      // Hand the caret back only once nothing is in flight: a newer take may
      // already be recording, and focusing then would fight the microphone.
      if (!unmountedRef.current && takesRef.current.size === 0) {
        focusInput()
      }
    }
  }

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

  const start = async () => {
    if (!onTranscribeAudio) {
      notify({ kind: 'warning', title: voiceCopy.unavailable, message: voiceCopy.transcriptionUnavailable })

      return
    }

    if (micOpenRef.current || unmountedRef.current) {
      return
    }

    const owner = resolveOwnerNow(ownerRef.current)
    const id = nextIdRef.current++
    const stream = liveStream(owner, id)
    const dictation: Dictation = { id, live: stream.session, owner, warmup: Promise.resolve() }
    takesRef.current.set(dictation.id, dictation)
    micOpenRef.current = dictation
    // Take the preview over and blank it now, not once the microphone is open:
    // the previous take's words are already in the composer, and showing them
    // again while this take starts reads as text being recorded twice.
    partialTakeRef.current = id
    setPartial('')

    try {
      await handle.start({
        onError: error => notifyError(error, voiceCopy.recordingFailed),
        onPcm: stream.push,
        onPcmRate: stream.open
      })

      if (micOpenRef.current !== dictation) {
        // Stopped (or unmounted) while the microphone was opening: the recorder
        // is live but has no owner, so close it rather than leave a hot mic.
        if (!unmountedRef.current) {
          void handle.stop()
        }

        return
      }

      // The mic is open, so a transcript is coming: warm the backend's STT
      // engine now so a cold local model loads while the user is still
      // speaking instead of inside the transcription timeout (#105955).
      // Fire-and-forget for the MIC UX — but keep the promise: stop() awaits
      // it as the readiness barrier before transcription (see above).
      dictation.warmup = syncSttLease(VOICE_INPUT_LEASE, true, owner)
      startedAtRef.current = Date.now()
      setElapsedSeconds(0)
      setVoiceStatus('recording')
      recordFeatureUse('voice_dictation')
      intervalRef.current = window.setInterval(() => setElapsedSeconds((Date.now() - startedAtRef.current) / 1000), 250)
      const cap = Math.max(1, Math.min(Math.trunc(maxRecordingSeconds), 600))
      timeoutRef.current = window.setTimeout(() => void stop(), cap * 1000)
    } catch (error) {
      if (micOpenRef.current !== dictation) {
        return
      }

      micOpenRef.current = null
      settle(dictation, null, false)
      notifyError(error, voiceCopy.recordingFailed)
    }
  }

  // Live dictation plumbing for one take: chunks captured before the socket opens are buffered
  // (bounded) and flushed, so the first words reach the provider too. `session()` is null when the
  // host has no live wire, or when the meter never reported a rate (no PCM tap this take).
  const liveStream = (owner: ResolvedOwner, takeId: number) => {
    let session: DictationStreamSession | null = null
    let settled = false
    let buffered: ArrayBuffer[] = []
    let opening: Promise<DictationStreamSession | null> | null = null

    const open = (sampleRate: number) => {
      opening = (async () => {
        const config = await fetchVoiceClientConfigFor(owner).catch(() => null)

        const opened = config?.stt.streaming
          ? await openDictationStream(owner, sampleRate, text => {
              // A slow take can still be finishing when the next one starts: its
              // late partial must not paint over the new take's preview.
              if (partialTakeRef.current === takeId) {
                setPartial(text)
              }
            })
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
      }
    }

    return { open, push, session: () => opening ?? Promise.resolve(null) }
  }

  // Dismiss a take without transcribing it (the strip's × and Esc). The mic closes, the audio is
  // discarded, and the STT lease is released exactly as a normal settle would. A take already
  // stopped is past the point of dismissing: its audio is with the transcriber, so it finishes and
  // lands in its own place in the draft.
  const cancel = () => {
    clearTimers()
    const dictation = micOpenRef.current
    micOpenRef.current = null
    stoppingRef.current = false
    // The take being dismissed owns whatever preview is on screen; nothing else may own it while
    // the microphone is open.
    partialTakeRef.current = null
    setPartial('')
    // Synchronous teardown: the next dictation must not race the old MediaRecorder's onstop
    // ("Capture already started" AbortError on a quick re-click).
    handle.cancel()

    if (dictation) {
      takesRef.current.delete(dictation.id)
      void dictation.live?.().then(session => session?.cancel())
      queueInsert(dictation, null) // the ordered inserter must not wait on it
      releaseIfNoTakeFor(dictation.owner)
    }

    syncStatus()
  }

  // Start/stop the MICROPHONE, never the transcription: once a take is stopped
  // the button is available again even while that clip is still decoding.
  const dictate = () => {
    if (micOpenRef.current) {
      void stop()
    } else {
      void start()
    }
  }

  const stopAndSend = () => {
    if (micOpenRef.current) {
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
