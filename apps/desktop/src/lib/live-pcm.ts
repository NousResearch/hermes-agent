/** PCM16 helpers shared by the WebSocket live voice engines (Gemini Live, Grok Voice). */

export function base64FromBytes(bytes: Uint8Array): string {
  let binary = ''
  const step = 0x8000

  for (let i = 0; i < bytes.length; i += step) {
    const slice = bytes.subarray(i, i + step)
    binary += String.fromCharCode(...slice)
  }

  return btoa(binary)
}

export function bytesFromBase64(b64: string): Uint8Array {
  const binary = atob(b64)
  const out = new Uint8Array(binary.length)

  for (let i = 0; i < binary.length; i += 1) {
    out[i] = binary.charCodeAt(i)
  }

  return out
}

export function resampleLinear(input: Float32Array, fromRate: number, toRate: number): Float32Array {
  if (fromRate === toRate || fromRate <= 0 || toRate <= 0 || input.length === 0) {
    return input
  }

  const ratio = fromRate / toRate
  const length = Math.floor(input.length / ratio)
  const out = new Float32Array(length)

  for (let i = 0; i < length; i += 1) {
    const pos = i * ratio
    const idx = Math.floor(pos)
    const frac = pos - idx
    const a = input[idx] ?? 0
    const b = idx + 1 < input.length ? input[idx + 1] : a
    out[i] = a + (b - a) * frac
  }

  return out
}

export function float32ToPcm16(input: Float32Array): Int16Array {
  const out = new Int16Array(input.length)

  for (let i = 0; i < input.length; i += 1) {
    const sample = Math.max(-1, Math.min(1, input[i]))
    out[i] = sample < 0 ? sample * 0x8000 : sample * 0x7fff
  }

  return out
}
