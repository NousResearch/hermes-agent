import { blobToDataUrl } from '@/app/session/hooks/use-prompt-actions/utils'
import { type ResolvedOwner, transcribeAudio } from '@/hermes'
import { assertOwnerSttEnabled } from '@/lib/stt-gate'

/** One dictation clip to text for a surface with no transcription of its own
 *  (a session tile, a plugin's text field): client-direct first (the profile's
 *  own STT provider, no gateway audio hop), the gateway relay when the provider
 *  is not client-callable. Same ladder as the main composer's
 *  `transcribeVoiceAudio`. `owner` is the recording's owner, resolved when its
 *  mic opened; its speech-to-text switch gates the take like the composer's. */
export async function transcribeVoiceClip(audio: Blob, owner?: ResolvedOwner): Promise<string> {
  await assertOwnerSttEnabled(owner)

  const { transcribeAudioClientDirect } = await import('@/lib/voice-client-direct')
  const direct = await transcribeAudioClientDirect(audio, owner)

  if (direct !== null) {
    return direct
  }

  return (await transcribeAudio(await blobToDataUrl(audio), audio.type, owner)).transcript
}
