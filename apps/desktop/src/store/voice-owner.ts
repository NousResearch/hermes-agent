import { atom, computed } from 'nanostores'

/** The composer holding voice input across every tab, tile and window of this app: the last to
 *  start wins (#140954). `remote`: claimed in another window, which holds its own speech lease. */
export interface VoiceOwner {
  conversation: boolean
  /** Of a `remote` claim: its window holds the claim's lock, so the claim ends with that window. */
  live?: boolean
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
  // Without the lock a window that crashed mid-dictation would keep every other one silent for good.
  (open, owner) => open > 0 || (owner?.conversation === false && (!owner.remote || owner.live === true))
)

export const countDictation = (change: -1 | 1) => $dictations.set($dictations.get() + change)

// Web Locks need a secure page, and so does the microphone: where they are missing nobody dictates.
const locks = () => (typeof navigator === 'undefined' ? undefined : navigator.locks)

/** Hold a lock for as long as this claim stands. The browser frees it when the window closes or
 *  crashes, without a timer that a throttled background tab would miss. */
function holdClaim(token: string, startedAt: number): void {
  const claim = $voiceOwner.get()
  const lock = `hermes:voice-owner:${token}:${startedAt}`

  void locks()
    ?.request(lock, () => {
      if ($voiceOwner.get() !== claim) {
        return
      }

      channel?.postMessage({ held: { lock, startedAt } })

      return new Promise<void>(resolve => {
        const stop = $voiceOwner.listen(() => {
          stop()
          resolve()
        })
      })
    })
    .catch(() => undefined)
}

/** Another window holds its claim's lock: the claim ends when that lock is free. */
function followClaim(lock: string): void {
  const owner = $voiceOwner.get()
  const waiting = owner && locks()

  if (!waiting) {
    return
  }

  const claim: VoiceOwner = { ...owner, live: true }
  $voiceOwner.set(claim)
  void waiting
    .request(lock, () => {
      if ($voiceOwner.get() === claim) {
        $voiceOwner.set(null)
      }
    })
    .catch(() => undefined)
}

export const mintVoiceToken = () => `${WINDOW_ID}:${++minted}`

export function claimVoice(token: string, conversation: boolean): void {
  latestStart = performance.timeOrigin + performance.now()
  latestToken = token
  $voiceOwner.set({ conversation, token })
  channel?.postMessage({ claim: { conversation, token, startedAt: latestStart } })
  holdClaim(token, latestStart)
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
  } else if (data?.held) {
    if ($voiceOwner.get()?.remote && data.held.startedAt === latestStart) {
      followClaim(data.held.lock)
    }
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
