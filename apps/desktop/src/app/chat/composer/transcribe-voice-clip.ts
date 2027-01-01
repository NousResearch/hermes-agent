import { blobToDataUrl } from '@/app/session/hooks/use-prompt-actions/utils'
import { type ResolvedOwner, resolveOwnerNow, transcribeAudio } from '@/hermes'
import { assertOwnerSttEnabled } from '@/lib/stt-gate'
import { DirectSttError, transcribeAudioClientDirect } from '@/lib/voice-client-direct'

// Providers also cap one request by length (gpt-4o-transcribe drops words past ~8 minutes and refuses 23).
// The gateway knows those limits and splits the audio, so a longer take goes there: ~6 minutes of 32 kbit/s.
const MAX_DIRECT_BYTES = 1_500_000

/** One recorded take, pinned to the connection and profile that opened the mic.
 *  `handsFree`: an open-mic take, on whichever path writes it down. */
export async function transcribeVoiceClip(
  audio: Blob,
  owner: ResolvedOwner = resolveOwnerNow(),
  handsFree = false
): Promise<string> {
  await assertOwnerSttEnabled(owner)

  // Some recorders label M4A as mp4a-latm. Without a known type the direct upload gets
  // a .mp4a-latm filename and the gateway writes a .webm. Preserve the bytes on both paths.
  const clip = audio.type.split(';')[0] === 'audio/mp4a-latm' ? audio.slice(0, audio.size, 'audio/m4a') : audio

  try {
    const direct = clip.size > MAX_DIRECT_BYTES ? null : await transcribeAudioClientDirect(clip, owner, handsFree)

    if (direct !== null) {
      return direct
    }
  } catch (error) {
    if (!(error instanceof DirectSttError) || !error.canRelay) {
      throw error
    }

    // Log only the failure category. A provider's response can contain private data.
    console.warn(`[voice-stt] direct transcription failed (${error.reason}), trying the recording's gateway`)
    // The owner may have switched STT off while the direct request was pending.
    await assertOwnerSttEnabled(owner)
  }

  return (await transcribeAudio(await blobToDataUrl(clip), clip.type, owner, handsFree)).transcript
}
