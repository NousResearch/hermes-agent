import { transcribeVoiceClip } from '../transcribe-voice-clip'
import type { VoiceActivityState, VoiceStatus } from '../types'

import { useVoiceRecorder } from './use-voice-recorder'

/** A session tile's cap, the composer default. */
const MAX_RECORDING_SECONDS = 120

export interface SurfaceDictation {
  /** Live state for the recording strip (status, elapsed time, waveform levels, partial text). */
  activity: VoiceActivityState
  /** Dismiss the take without transcribing it. */
  cancel: () => void
  /** Start dictating, or stop and transcribe the take in progress. */
  dictate: () => void
  /** Stop and hand the transcript to `onTranscriptAndSend` (to `onTranscript` when there is none). */
  stopAndSend: () => void
  status: VoiceStatus
}

/**
 * Push-to-talk dictation for a text field outside the chat composer (a plugin's input): the
 * composer's own recorder (mic, live STT, warm-up lease) and a session tile's transcription
 * ladder. The settled transcript goes to `onTranscript`, the way a chat's dictation goes to its
 * draft; pair it with `PortalDictationStrip` so the open mic is always visible.
 */
export function useSurfaceDictation({
  focusInput,
  onTranscript,
  onTranscriptAndSend,
  owner
}: {
  focusInput: () => void
  onTranscript: (text: string) => void
  onTranscriptAndSend?: (text: string) => void
  /** The surface's session owner: the mic warm-up, STT settings and transcription go to this
   *  connection and profile, not whichever the window has in front. */
  owner: { connectionId: null | string; profile: null | string }
}): SurfaceDictation {
  const { cancel, dictate, stopAndSend, voiceActivityState, voiceStatus } = useVoiceRecorder({
    focusInput,
    maxRecordingSeconds: MAX_RECORDING_SECONDS,
    onTranscribeAudio: transcribeVoiceClip,
    onTranscript,
    // Without a send of its own, ↑ still keeps the words: they land like a plain stop.
    onTranscriptAndSend: onTranscriptAndSend ?? (text => text.trim() && onTranscript(text)),
    owner
  })

  return { activity: voiceActivityState, cancel, dictate, status: voiceStatus, stopAndSend }
}
