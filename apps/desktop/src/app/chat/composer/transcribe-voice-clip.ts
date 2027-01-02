import { blobToDataUrl } from '@/app/session/hooks/use-prompt-actions/utils'
import { type ResolvedOwner, resolveOwnerNow, transcribeAudio } from '@/hermes'
import { assertOwnerSttEnabled } from '@/lib/stt-gate'
import { DirectSttError, fetchVoiceClientConfigFor, transcribeAudioClientDirect } from '@/lib/voice-client-direct'

// Services that limit the LENGTH of one request (speech/transcription/chunking.py), with the size a take reaches
// shortly before it at 32 kbit/s: OpenAI's older models cut off or time out past 7-10 minutes, Mistral stops at 60.
const LENGTH_LIMITED_OPENAI_MODELS = ['gpt-4o-transcribe', 'gpt-4o-mini-transcribe', 'whisper-1']
const OPENAI_MAX_DIRECT_BYTES = 1_500_000
const MISTRAL_MAX_DIRECT_BYTES = 10_000_000

/** Whether only the gateway can write this take down whole: it splits audio over a service's length limit.
 *  Any other address (a speech server perhaps only this machine can reach) gets the take directly at any size. */
async function needsSplitting(clip: Blob, owner: ResolvedOwner): Promise<boolean> {
  if (clip.size <= OPENAI_MAX_DIRECT_BYTES) {
    return false
  }

  const stt = (await fetchVoiceClientConfigFor(owner))?.stt

  if (stt?.mode !== 'direct') {
    return false
  }

  if (stt.provider === 'mistral') {
    return clip.size > MISTRAL_MAX_DIRECT_BYTES
  }

  return (
    stt.provider === 'openai' &&
    LENGTH_LIMITED_OPENAI_MODELS.includes(stt.model ?? '') &&
    /^https?:\/\/([\w-]+\.)?api\.openai\.com(?=[:/]|$)/i.test(stt.base_url)
  )
}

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

  const relay = async () =>
    (await transcribeAudio(await blobToDataUrl(clip), clip.type, owner, handsFree)).transcript

  const split = await needsSplitting(clip, owner)

  if (split) {
    try {
      return await relay()
    } catch (error) {
      // Over the gateway's own size limit: the recording itself is the problem.
      if (/\b413: /.test(String(error))) {
        throw error
      }

      console.warn('[voice-stt] the gateway could not transcribe a long recording, trying the provider directly')
      await assertOwnerSttEnabled(owner)
    }
  }

  try {
    const direct = await transcribeAudioClientDirect(clip, owner, handsFree)

    if (direct !== null) {
      return direct
    }
  } catch (error) {
    if (split || !(error instanceof DirectSttError) || !error.canRelay) {
      throw error
    }

    // Log only the failure category. A provider's response can contain private data.
    console.warn(`[voice-stt] direct transcription failed (${error.reason}), trying the recording's gateway`)
    // The owner may have switched STT off while the direct request was pending.
    await assertOwnerSttEnabled(owner)
  }

  return relay()
}
