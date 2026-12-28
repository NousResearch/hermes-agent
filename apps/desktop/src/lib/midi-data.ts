import { bytesFromBase64 } from './live-pcm'

export const MAX_MIDI_PREVIEW_BYTES = 16 * 1024 * 1024

export function formatMidiClock(seconds: number) {
  return `${Math.floor(seconds / 60)}:${String(Math.floor(seconds % 60)).padStart(2, '0')}`
}

export function checkMidiSize(bytes: number) {
  if (bytes > MAX_MIDI_PREVIEW_BYTES) {
    throw new Error(`MIDI file is too large to preview (${(bytes / (1024 * 1024)).toFixed(1)} MB)`)
  }
}

export function hasMidiHeader(data: Uint8Array): boolean {
  return data.byteLength >= 4 && String.fromCharCode(...data.subarray(0, 4)) === 'MThd'
}

function decodePercentBinary(payload: string): Uint8Array {
  const out = new Uint8Array(Math.min(payload.length, MAX_MIDI_PREVIEW_BYTES))
  let length = 0
  for (let i = 0; i < payload.length; i += 1) {
    checkMidiSize(length + 1)
    const ch = payload.charCodeAt(i)

    if (ch === 0x25) {
      if (i + 2 >= payload.length) {
        throw new Error('Malformed percent-encoding in MIDI data URL')
      }

      const hex = payload.slice(i + 1, i + 3)

      if (!/^[0-9a-fA-F]{2}$/.test(hex)) {
        throw new Error('Malformed percent-encoding in MIDI data URL')
      }

      out[length++] = Number.parseInt(hex, 16)
      i += 2
    } else {
      out[length++] = ch & 0xff
    }
  }

  return out.subarray(0, length)
}

export function dataUrlToUint8Array(dataUrl: string): Uint8Array {
  const comma = dataUrl.indexOf(',')

  if (comma < 0 || !dataUrl.startsWith('data:')) {
    throw new Error('Invalid MIDI data URL')
  }

  const metadata = dataUrl.slice(5, comma).split(';').map(part => part.trim().toLowerCase())
  const payload = dataUrl.slice(comma + 1)

  if (metadata.includes('base64')) {
    const encoded = payload.replace(/[\t\n\f\r ]/g, '')
    const padding = encoded.endsWith('==') ? 2 : encoded.endsWith('=') ? 1 : 0
    checkMidiSize(Math.floor(((encoded.length - padding) * 3) / 4))
    return bytesFromBase64(encoded)
  }

  return decodePercentBinary(payload)
}
