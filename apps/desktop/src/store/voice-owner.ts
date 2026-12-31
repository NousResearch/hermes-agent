import { atom, computed } from 'nanostores'

/** The composer holding voice input across every tab, tile and window of this app: the last to
 *  start wins (#140954). `remote`: claimed in another window, which holds its own speech lease. */
export interface VoiceOwner {
  conversation: boolean
  remote?: boolean
  token: string
}

export const $voiceOwner = atom<null | VoiceOwner>(null)

// Each window is its own renderer: claims and releases cross over this channel. A
// BroadcastChannel never delivers to its own poster.
const channel = typeof BroadcastChannel === 'undefined' ? null : new BroadcastChannel('hermes:voice-owner')
const WINDOW_ID = Math.random().toString(36).slice(2, 10)
let minted = 0

// Claims can cross in flight between windows. Order by the start gesture on
// the shared performance timeline, even if the newer take has already ended.
let latestStart = 0
let latestToken = ''

// Dictations of this window, from the press that opens the mic until the transcript settled. Counted
// apart from the owner: a dictation outside every composer claims no ownership.
const $dictations = atom(0)

/** The microphone is being opened or used for dictation: no reply is read aloud over it. */
export const $dictating = computed(
  [$dictations, $voiceOwner],
  (open, owner) => open > 0 || owner?.conversation === false
)

export const countDictation = (change: -1 | 1) => $dictations.set($dictations.get() + change)

export const mintVoiceToken = () => `${WINDOW_ID}:${++minted}`

export function claimVoice(token: string, conversation: boolean): void {
  latestStart = performance.timeOrigin + performance.now()
  latestToken = token
  $voiceOwner.set({ conversation, token })
  channel?.postMessage({ claim: { conversation, token, startedAt: latestStart } })
}

export function releaseVoice(token: string): void {
  if ($voiceOwner.get()?.token === token) {
    $voiceOwner.set(null)
    channel?.postMessage({ release: token })
  }
}

/** Another composer's voice conversation is live; `sameWindow` counts only this window's. */
export function conversationElsewhere(token: string, sameWindow = false): boolean {
  const owner = $voiceOwner.get()

  return Boolean(owner?.conversation && owner.token !== token && !(sameWindow && owner.remote))
}

channel?.addEventListener('message', ({ data }: MessageEvent) => {
  if (data?.claim) {
    const startedAt = data.claim.startedAt ?? performance.timeOrigin + performance.now()

    if (startedAt < latestStart || (startedAt === latestStart && data.claim.token <= latestToken)) {
      return
    }

    latestStart = startedAt
    latestToken = data.claim.token
    $voiceOwner.set({ ...data.claim, remote: true })
  } else if (data?.release && $voiceOwner.get()?.token === data.release) {
    $voiceOwner.set(null)
  }
})

// A window closed mid-call never unmounts its composers: let the other windows know.
globalThis.addEventListener?.('pagehide', () => {
  const owner = $voiceOwner.get()

  if (owner && !owner.remote) {
    releaseVoice(owner.token)
  }
})
