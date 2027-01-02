// Playback trace, off by default: every audio element and PCM buffer that is created and started,
// so a log can show that the same AUDIO played twice, not merely that the same text was sent twice.
//
//   uid    <kind>#<epoch>.<chunk>@<attempt>; `epoch` advances on every stop. A repeated uid is the
//          same buffer played again.
//   hash   FNV-1a 32-bit over the payload. Two uids with one hash are the same bytes played twice.
//   utter  the utterance the audio belongs to (source / messageId / turn id).
//
// Renderer diagnostics reach desktop.log only at ERROR level (electron/renderer-log.ts), hence
// console.error. Capped per key: full detail for the first few, then every Nth with a running n=.
const DBG_FULL_DETAIL = 8
const DBG_EVERY_NTH = 20
const DBG_MAX_KEYS = 128
// A user Stop is rare and decides what is read next: always logged.
const DBG_ALWAYS = new Set(['halt'])

const counts = new Map<string, number>()

// Off unless switched on: `window.__hermesVoiceAudioDebug = true`.
let audioDebugOn = false

export function setVoiceAudioDebug(enabled: boolean): void {
  audioDebugOn = enabled
}

if (typeof window !== 'undefined') {
  Object.defineProperty(window, '__hermesVoiceAudioDebug', {
    configurable: true,
    get: () => audioDebugOn,
    set: (value: unknown) => {
      setVoiceAudioDebug(Boolean(value))
    }
  })
}

export function audioTrace(key: string, detail: string): void {
  if (!audioDebugOn) {
    return
  }

  const n = (counts.get(key) ?? 0) + 1
  counts.set(key, n)

  if (counts.size > DBG_MAX_KEYS) {
    counts.clear()
    counts.set(key, n)
  }

  if (!DBG_ALWAYS.has(key) && n > DBG_FULL_DETAIL && n % DBG_EVERY_NTH !== 0) {
    return
  }

  console.error(`[AUTO-SPEAK-DBG] ${key} n=${n} ${detail}`)
}

/** FNV-1a 32-bit, hex. Identity of the exact audio payload. */
export function audioHash(input: ArrayBuffer | Uint8Array | string): string {
  let bytes: Uint8Array

  if (typeof input === 'string') {
    bytes = new TextEncoder().encode(input)
  } else if (input instanceof Uint8Array) {
    bytes = input
  } else {
    bytes = new Uint8Array(input)
  }

  let h = 0x811c9dc5

  for (let i = 0; i < bytes.length; i += 1) {
    h ^= bytes[i]
    h = Math.imul(h, 0x01000193)
  }

  return (h >>> 0).toString(16).padStart(8, '0')
}

/** Stable label for the utterance an audio payload belongs to. */
export function describeUtterance(options: {
  messageId?: string | null
  source?: string | null
  utterance?: string | null
}): string {
  return `${options.source ?? '-'}/${options.messageId ?? '-'}/u=${options.utterance ?? '-'}`
}
