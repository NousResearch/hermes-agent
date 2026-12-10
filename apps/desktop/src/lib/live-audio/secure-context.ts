// Feature detection for live voice. getUserMedia only exists in a secure context, so an iPhone
// reaching the dashboard over plain http:// (a LAN address, say) has no microphone API at all;
// telling that apart from a denied permission is what lets the UI name the real fix.

export type LiveAudioUnsupportedReason = 'insecure-context' | 'no-audio-context' | 'no-media-devices'

export type LiveAudioSupport = { ok: true } | { ok: false; reason: LiveAudioUnsupportedReason }

export interface LiveAudioEnvironment {
  AudioContextCtor: typeof AudioContext | undefined
  isSecureContext: boolean
  mediaDevices: Pick<MediaDevices, 'getUserMedia'> | undefined
}

interface WebkitAudioWindow {
  webkitAudioContext?: typeof AudioContext
}

export class LiveAudioUnsupportedError extends Error {
  readonly reason: LiveAudioUnsupportedReason

  constructor(reason: LiveAudioUnsupportedReason) {
    super(`Live audio is unavailable: ${reason}`)
    this.name = 'LiveAudioUnsupportedError'
    this.reason = reason
  }
}

export function liveAudioEnvironment(): LiveAudioEnvironment {
  if (typeof window === 'undefined') {
    return { AudioContextCtor: undefined, isSecureContext: false, mediaDevices: undefined }
  }

  return {
    // Older iOS WebKit only ships the prefixed constructor.
    AudioContextCtor: window.AudioContext ?? (window as unknown as WebkitAudioWindow).webkitAudioContext,
    isSecureContext: window.isSecureContext,
    mediaDevices: typeof navigator === 'undefined' ? undefined : navigator.mediaDevices
  }
}

/** Order matters: an insecure page also lacks mediaDevices, and "use HTTPS" is the actionable answer. */
export function liveAudioSupport(env: LiveAudioEnvironment = liveAudioEnvironment()): LiveAudioSupport {
  if (!env.isSecureContext) {
    return { ok: false, reason: 'insecure-context' }
  }

  if (!env.mediaDevices || typeof env.mediaDevices.getUserMedia !== 'function') {
    return { ok: false, reason: 'no-media-devices' }
  }

  if (!env.AudioContextCtor) {
    return { ok: false, reason: 'no-audio-context' }
  }

  return { ok: true }
}

/**
 * Phones and tablets, where the speaker sits next to the microphone and echo cancellation is not
 * trustworthy enough to let the model hear its own voice. iPadOS reports a desktop user agent, so
 * this reads touch capability instead of sniffing the UA.
 */
export function isTouchAudioDevice(nav?: Navigator, win?: Window): boolean {
  const navigatorRef = nav ?? (typeof navigator === 'undefined' ? undefined : navigator)
  const windowRef = win ?? (typeof window === 'undefined' ? undefined : window)

  if (!navigatorRef || !windowRef || !(navigatorRef.maxTouchPoints > 0)) {
    return false
  }

  return typeof windowRef.matchMedia === 'function' && windowRef.matchMedia('(pointer: coarse)').matches
}
