import type { OwnerScope } from '@/api/client'
import { speakText } from '@/hermes'

import { sanitizeTextForSpeech } from './speech-text'
import { type DirectTtsConfig, directTtsConfig, synthesizeSpeechClientDirect } from './voice-client-direct'
import { decodeSpeechAudio } from './voice-playback'

/**
 * Pre-synthesized acknowledgement lines (lib/voice-acknowledgement.ts). Synthesizing
 * "One moment." when the gate fires put 1.5-2.4 s of TTS round trip between the gate and
 * the first sound; the lines are few and fixed per locale, so they are rendered once per
 * voice and played from memory.
 *
 * Keyed by the voice that renders them: a client-direct provider/model/voice change misses
 * and re-renders. A relay voice is opaque to the renderer, so relay clips are re-rendered
 * at each Voice Chat start instead.
 */

interface Clip {
  buffer: AudioBuffer | null
  ready: Promise<AudioBuffer | null>
}

const clips = new Map<string, Clip>()

function voiceKey(tts: DirectTtsConfig | null, owner?: OwnerScope): string {
  return tts
    ? ['direct', tts.provider, tts.base_url, tts.model, tts.voice, tts.speed].join('|')
    : `relay|${owner?.connectionId ?? ''}|${owner?.profile ?? ''}`
}

async function render(tts: DirectTtsConfig | null, text: string, owner?: OwnerScope): Promise<AudioBuffer> {
  const bytes = tts
    ? await synthesizeSpeechClientDirect(tts, text)
    : await (await fetch((await speakText(text, owner)).data_url)).arrayBuffer()

  return decodeSpeechAudio(bytes)
}

function renderInto(key: string, tts: DirectTtsConfig | null, text: string, owner?: OwnerScope): Clip {
  // A re-render keeps playing the previous clip until the new one is ready.
  const clip: Clip = { buffer: clips.get(key)?.buffer ?? null, ready: Promise.resolve(null) }

  clip.ready = render(tts, text, owner).then(
    buffer => (clip.buffer = buffer),
    () => {
      if (!clip.buffer && clips.get(key) === clip) {
        clips.delete(key)
      }

      return clip.buffer
    }
  )
  clips.set(key, clip)

  return clip
}

/** Render every line not yet cached for the owner's current voice. `fresh` re-renders
 *  relay clips (a Voice Chat start). Never rejects: a failed line is simply not cached. */
export async function warmVoiceAcks(
  lines: readonly string[],
  owner?: OwnerScope,
  { fresh = false }: { fresh?: boolean } = {}
): Promise<void> {
  const tts = await directTtsConfig(owner).catch(() => null)
  const voice = voiceKey(tts, owner)

  await Promise.all(
    lines
      .filter(Boolean)
      .map(text => sanitizeTextForSpeech(text, tts?.preprocessing))
      .filter(Boolean)
      .map(text => {
        const key = `${voice}|${text}`
        const cached = clips.get(key)

        return (cached && !(fresh && !tts) ? cached : renderInto(key, tts, text, owner)).ready
      })
  )
}

/** The rendered clip for `line` in the owner's current voice, or null (not rendered yet,
 *  or the voice changed: then every line in `lines` is rendered for next time). */
export async function cachedVoiceAck(
  line: string,
  owner: OwnerScope | undefined,
  lines: readonly string[]
): Promise<AudioBuffer | null> {
  const tts = await directTtsConfig(owner).catch(() => null)
  const clip = clips.get(`${voiceKey(tts, owner)}|${sanitizeTextForSpeech(line, tts?.preprocessing)}`)

  if (!clip) {
    void warmVoiceAcks(lines, owner)
  }

  return clip?.buffer ?? null
}
