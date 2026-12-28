import { bytesFromBase64 } from './live-pcm'

export const MAX_MIDI_PREVIEW_BYTES = 16 * 1024 * 1024

export function dataUrlToUint8Array(url: string) {
  const comma = url.indexOf(',')
  if (!url.startsWith('data:') || !url.slice(0, comma).endsWith(';base64') || comma < 0) {
    throw new Error('Invalid MIDI source')
  }
  if (url.length - comma - 1 > 4 * Math.ceil(MAX_MIDI_PREVIEW_BYTES / 3)) {
    throw new Error('MIDI file too large')
  }
  return bytesFromBase64(url.slice(comma + 1))
}
