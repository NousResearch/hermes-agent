import { hostHas } from '@/lib/host-capabilities'

// A browser refuses sound until the user has touched the page, and refuses it in two ways:
// `audio.play()` rejects, while an AudioContext stays suspended and its `resume()` never settles.
// Everything the Webapp speaks therefore goes through one context and one <audio> element, which a
// single gesture unlocks for good. Native Desktop allows sound without a gesture and skips all this.

// Long enough for an allowed page to start its audio device, short enough to read as an answer.
const PROBE_MS = 600
// The tap that unlocks may also be the one that opens another chat: let its click land first.
const GESTURE_SETTLE_MS = 250
const GESTURES = ['pointerup', 'touchend', 'click', 'keydown'] as const
// A tap, not a scroll, drag or long press: the limits the composer's touch buttons use.
const TAP_MAX_MOVE_PX = 10
const TAP_MAX_MS = 500
/** On a control that silences speech: a press there never counts as asking to hear the reply. */
export const STOPS_SPEECH = 'data-stops-speech'
// A key press inside a control belongs to it; one that activates it arrives as a click.
const KEY_OWNER = 'a, button, input, select, summary, textarea, [contenteditable], [role]'

let context: AudioContext | null = null
let element: HTMLAudioElement | null = null
let elementReady = false
let elementTry: Promise<void> | null = null
let silentClip = ''

/** One long-lived context: a fresh one per clip costs a device spin-up before the first sample. */
export function sharedSpeechContext(): AudioContext {
  context ??= new AudioContext()

  if (context.state !== 'running') {
    void context.resume().catch(() => undefined)
  }

  return context
}

/** The element a spoken reply plays in: the unlocked one in a browser, a fresh one on Desktop. */
export function speechElement(src: string): HTMLAudioElement {
  if (!element || !hostHas('gestureGatedSound')) {
    return new Audio(src)
  }

  element.src = src

  return element
}

/** 50 ms of silence as a WAV data URL (8 kHz, 8 bit, mono). */
function silence(): string {
  if (!silentClip) {
    const samples = 400
    const bytes = new Uint8Array(44 + samples).fill(128)
    const view = new DataView(bytes.buffer)
    const text = (at: number, value: string) => bytes.set(new TextEncoder().encode(value), at)

    text(0, 'RIFF')
    view.setUint32(4, 36 + samples, true)
    text(8, 'WAVEfmt ')
    view.setUint32(16, 16, true)
    view.setUint16(20, 1, true)
    view.setUint16(22, 1, true)
    view.setUint32(24, 8_000, true)
    view.setUint32(28, 8_000, true)
    view.setUint16(32, 1, true)
    view.setUint16(34, 8, true)
    text(36, 'data')
    view.setUint32(40, samples, true)
    silentClip = `data:audio/wav;base64,${btoa(String.fromCharCode(...bytes))}`
  }

  return silentClip
}

const isUnlocked = () => elementReady && context?.state === 'running'

/** Ask the browser for sound. Counts only inside a gesture, or on a page that already had one. */
async function unlock(): Promise<void> {
  const resumed = sharedSpeechContext().resume()

  if (!elementReady) {
    element ??= new Audio()

    // One `src` per element at a time: a gesture while a refused try is still open plays it again.
    if (!elementTry) {
      element.src = silence()
    }

    const attempt = element.play().then(() => void (elementReady = true))
    elementTry = attempt
    await attempt.finally(() => {
      if (elementTry === attempt) {
        elementTry = null
      }
    })
  }

  await resumed
}

/** Run `act` on every tap or key press (contributed in #170931). Returns the disarm. */
function onGesture(act: (event: Event) => void): () => void {
  GESTURES.forEach(name => window.addEventListener(name, act, true))

  return () => GESTURES.forEach(name => window.removeEventListener(name, act, true))
}

const gated = () => hostHas('gestureGatedSound') && typeof AudioContext !== 'undefined'

/** Whether sound needs no gesture any more, without asking the browser. */
export const soundUnlocked = (): boolean => !gated() || isUnlocked()

/** Unlock sound from the user's next gesture, so a later reply starts by itself. Safari allows
 *  only what was started inside a gesture; Chromium needs just the gesture. Returns the disarm. */
export function unlockSoundOnGesture(): () => void {
  if (!gated() || isUnlocked()) {
    return () => undefined
  }

  const disarm = onGesture(() => {
    void unlock().then(disarm, () => undefined)
  })

  return disarm
}

/** Whether a reply can be heard now. */
export async function soundAllowed(): Promise<boolean> {
  if (!gated() || isUnlocked()) {
    return true
  }

  const refused = new Promise<void>(resolve => window.setTimeout(resolve, PROBE_MS))

  await Promise.race([unlock().catch(() => refused), refused])

  return isUnlocked()
}

/** Tells the inputs that ask for the waiting reply (a tap, a click, Enter or Space) from the ones
 *  that merely may unlock sound (Tab, arrows, Escape, a scroll's end). */
function askWatcher(): (event: Event) => boolean {
  let press: null | PointerEvent = null

  return event => {
    const target = event.target instanceof Element ? event.target : null
    const began = press

    if (event.type.startsWith('pointer')) {
      press = event.type === 'pointerdown' && (event as PointerEvent).isPrimary ? (event as PointerEvent) : null
    }

    if (target?.closest(`[${STOPS_SPEECH}]`)) {
      return false
    }

    if (event.type === 'keydown') {
      const { altKey, ctrlKey, key, metaKey } = event as KeyboardEvent

      return (key === 'Enter' || key === ' ') && !altKey && !ctrlKey && !metaKey && !target?.closest(KEY_OWNER)
    }

    if (event.type === 'pointerup' && began) {
      // iPhone Safari may send no click for a tap (#169453), so the tap itself asks.
      const { clientX, clientY, pointerType, timeStamp } = event as PointerEvent

      return (
        pointerType === 'touch' &&
        timeStamp - began.timeStamp <= TAP_MAX_MS &&
        Math.hypot(clientX - began.clientX, clientY - began.clientY) <= TAP_MAX_MOVE_PX
      )
    }

    return event.type === 'click'
  }
}

/** Resolves true once the user asked for the reply and sound is unlocked; false when `cancel` runs
 *  first or the tap took the user to another page. Unlocked sound alone never plays it. */
export function waitForSound(): { cancel: () => void; heard: Promise<boolean> } {
  const page = window.location.hash
  let cancel = (): void => undefined

  const heard = new Promise<boolean>(resolve => {
    const asks = askWatcher()
    let asked = false
    let settling: null | number = null

    const finish = (value: boolean) => {
      disarm()
      window.removeEventListener('pointerdown', onPress, true)

      if (settling !== null) {
        window.clearTimeout(settling)
      }

      resolve(value)
    }

    const check = () => {
      if (asked && isUnlocked()) {
        settling ??= window.setTimeout(() => finish(window.location.hash === page), GESTURE_SETTLE_MS)
      }
    }

    // Each new press speaks for itself: a tap the browser refused is not kept for a later Tab.
    const onPress = (event: Event) => {
      asked = asks(event)
    }

    const disarm = onGesture(event => {
      asked = asks(event) || (asked && event.type !== 'keydown')
      void unlock().then(check, () => undefined)
    })

    window.addEventListener('pointerdown', onPress, true)
    cancel = () => finish(false)
  })

  return { cancel: () => cancel(), heard }
}

export function forgetUnlockedSoundForTests(): void {
  context = null
  element = null
  elementReady = false
  elementTry = null
}
