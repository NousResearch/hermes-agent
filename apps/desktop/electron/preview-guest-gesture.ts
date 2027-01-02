import type { WebContents, WebFrameMain } from 'electron'

// Relative, not `@hermes/shared`: esbuild bundles electron/ without tsconfig paths.
import { isLetterKey } from '../../shared/src/letter-key'

/**
 * The user's last press in an in-app Browser page, and who may spend it (GHSA-9f4c-93c8-jc8g).
 *
 * Two witnesses, neither within a page's reach. That there was a press comes from the input events
 * Chromium hands the main process (`before-mouse-event` / `before-input-event`). Which frame got it
 * comes from our preload, which runs isolated in every frame and reports trusted events only; the
 * frame is `senderFrame`, never something the message says. `focusedFrame` would not do: an ad can
 * call `window.focus()`. A stalled ad can deliver its report late, so a report also says when its event
 * happened, and only counts for the press of that moment.
 *
 * As in Chromium, a press counts for the frame that got it, the frames around that one, and frames
 * of its origin. It admits one opening, whichever way that leaves the page.
 */

export const GUEST_PRESS_CHANNEL = 'hermes:preview-guest-press'
export const GUEST_SPEND_CHANNEL = 'hermes:preview-guest-spend-press'

/** Chromium's own transient-activation lifetime: sites fetch a token before opening the popup. */
export const GESTURE_LIFE_MS = 5_000

/** A print follows its press at once. */
const PRINT_LIFE_MS = 1_000

/** How far the page's clock and ours may disagree about one event (measured: under 1 ms, plus rounding). */
const CLOCK_SPREAD_MS = 2

const OPAQUE = 'null'

export type PressKind = 'key' | 'mouse' | 'touch'

interface Press {
  /** When main saw the input before this one: this press's own report is from later than that. */
  after: number
  at: number
  expires: number
  /** The button or key that is down; only its own release extends the press. */
  hold?: string
  /** Enter, Space or a pointer: what works a page's own Print button. */
  isPush: boolean
  kind: PressKind
}

interface PressedFrame {
  id: number
  link?: string
  /** It landed in a field: a click to type there, or typing. */
  isTyping: boolean
  origin: string
  /** Frame id to origin, for the pressed frame and every frame around it. */
  party: Map<number, string>
}

export interface PreviewGesture {
  /** Spend the press on a window request. A refusal spends nothing, so an ad cannot use it up. */
  takeForRequest: (request: { referrer?: { url?: string }; url: string }) => boolean
  /** Spend the press on a print that `frame` asks for. `isPart`: of a blank frame in it, where no press can be placed. `isForPrint`: ⌘/Ctrl+P, or a `javascript:` link. */
  takeForPrint: (frame: WebFrameMain, isPart: boolean) => null | { isForPrint: boolean }
}

interface KeyInput {
  alt?: boolean
  code?: string
  control?: boolean
  isAutoRepeat?: boolean
  key: string
  meta?: boolean
}

/** Keys that ask a page for something. A shortcut (Ctrl+C) or Escape does not; Ctrl+Enter on a link does. */
function isActivatingKey({ alt, control, isAutoRepeat, key, meta }: KeyInput): boolean {
  if (isAutoRepeat || ['Alt', 'Control', 'Escape', 'Meta', 'Shift', 'Tab'].includes(key)) {
    return false
  }

  return key === 'Enter' || !(alt || control || meta)
}

function describeFrame(frame: WebFrameMain, link: unknown, isTyping: boolean): PressedFrame {
  const party = new Map<number, string>()

  for (let at: null | WebFrameMain = frame; at; at = at.parent) {
    party.set(at.frameTreeNodeId, at.origin)
  }

  return { id: frame.frameTreeNodeId, isTyping, origin: frame.origin, party, ...(typeof link === 'string' && { link }) }
}

export function watchPreviewGesture(contents: WebContents): PreviewGesture {
  let press: null | Press = null
  let pressed: null | PressedFrame = null
  let lastInput = 0
  let printKeyAt = 0

  const live = () => press !== null && Date.now() < press.expires

  const clear = () => {
    press = null
    pressed = null
  }

  const saw = (kind: PressKind, activates: boolean, hold?: string, isPush = true) => {
    const at = Date.now()

    if (activates) {
      press = { after: lastInput, at, expires: at + GESTURE_LIFE_MS, hold, isPush, kind }
      pressed = null
    }

    lastInput = at
  }

  const release = (hold: string) => {
    if (press?.hold === hold && live()) {
      press.expires = Date.now() + GESTURE_LIFE_MS
    }
  }

  contents.on('before-mouse-event', (_event, { button, type }) => {
    if (type === 'mouseDown') {
      saw('mouse', button === 'left' || button === 'middle', `mouse ${button}`)
    } else if (type === 'mouseUp') {
      release(`mouse ${button}`)
    }
  })
  contents.on('before-input-event', (_event, input) => {
    if (input.type === 'keyUp') {
      release(`key ${input.code}`)
    } else {
      saw('key', isActivatingKey(input), `key ${input.code}`, input.key === 'Enter' || input.key === ' ')

      if ((input.control || input.meta) && !input.alt && !input.isAutoRepeat && isLetterKey(input, 'p')) {
        printKeyAt = Date.now()
      }
    }
  })
  // A touchscreen tap never becomes a browser-side mouse event.
  contents.on('input-event', (_event, input) => {
    if (input.type === 'gestureTap') {
      saw('touch', true)
    }
  })

  contents.ipc.on(GUEST_PRESS_CHANNEL, ({ senderFrame }, kind: unknown, at: unknown, link: unknown, isTyping: unknown) => {
    // An event is never later than main's own sight of it, but may be much earlier when main was busy.
    // So this press's report lies between the previous input and this one; any other is stale.
    if (
      !press ||
      !senderFrame ||
      kind !== press.kind ||
      typeof at !== 'number' ||
      !(at > press.after + CLOCK_SPREAD_MS && at <= press.at + CLOCK_SPREAD_MS)
    ) {
      return
    }

    // Main sees taps in the page's own process only, so a tap it saw was not in any other.
    if (kind === 'touch' && senderFrame.processId !== contents.mainFrame.processId) {
      return
    }

    pressed = describeFrame(senderFrame, link, isTyping === true)
  })

  // The press belonged to the page that was left, not to the one it led to.
  contents.on('did-navigate', clear)
  contents.on('did-frame-navigate', (_event, _url, _code, _status, _isMain, processId, routingId) => {
    const frame = contents.mainFrame.framesInSubtree.find(
      candidate => candidate.processId === processId && candidate.routingId === routingId
    )

    if (frame && frame.frameTreeNodeId === pressed?.id) {
      clear()
    }
  })

  const qualifies = (frame: WebFrameMain): boolean => {
    if (!pressed) {
      // No frame could be placed (scripts are off there, or two inputs ran together): only a page with
      // a single party in it leaves no doubt.
      const { mainFrame } = contents

      return (
        frame.frameTreeNodeId === mainFrame.frameTreeNodeId ||
        (frame.origin !== OPAQUE && frame.origin === mainFrame.origin)
      )
    }

    return (
      pressed.party.get(frame.frameTreeNodeId) === frame.origin ||
      (frame.origin !== OPAQUE && frame.origin === pressed.origin)
    )
  }

  const take = (allowed: () => boolean): boolean => {
    const granted = live() && allowed()

    if (granted) {
      clear()
    }

    return granted
  }

  // The one opening the preload makes itself (preview-guest-preload.ts) spends the press like any other.
  contents.ipc.on(GUEST_SPEND_CHANNEL, event => {
    const { senderFrame } = event
    event.returnValue = Boolean(senderFrame) && take(() => qualifies(senderFrame!))
  })

  const takeForPrint = (frame: WebFrameMain, isPart: boolean): null | { isForPrint: boolean } => {
    // The page took ⌘/Ctrl+P for itself.
    if (Date.now() - printKeyAt < PRINT_LIFE_MS) {
      printKeyAt = 0

      return { isForPrint: true }
    }

    const isForPrint = /^javascript:/i.test(pressed?.link ?? '')

    const mayPrint = () =>
      Boolean((pressed ? !pressed.isTyping : isPart) && press?.isPush) &&
      Date.now() < press!.expires - GESTURE_LIFE_MS + PRINT_LIFE_MS &&
      qualifies(frame)

    return take(mayPrint) ? { isForPrint } : null
  }

  return {
    takeForPrint,
    takeForRequest: ({ referrer, url }) =>
      take(() => {
        const everyFrame = () => contents.mainFrame.framesInSubtree.every(qualifies)

        // Electron names no asking frame, but Chromium fills the referrer from that frame's own
        // address. A page can blank it and cannot put another origin there.
        if (referrer?.url && URL.canParse(referrer.url)) {
          const asking = new URL(referrer.url).origin

          return pressed ? [...pressed.party.values()].includes(asking) : everyFrame()
        }

        // Blank: any frame could be asking. Fine when all of them qualify, or when this is the very
        // link the user clicked, which is the same page whoever asks for it.
        return pressed?.link === url || everyFrame()
      })
  }
}
