import type { WebContents, WebFrameMain } from 'electron'

/**
 * The user's last press in an in-app Browser page, and who may spend it (GHSA-9f4c-93c8-jc8g).
 *
 * Two witnesses, neither within a page's reach. That there was a press comes from the input events
 * Chromium hands the main process (`before-mouse-event` / `before-input-event`). Which frame got it
 * comes from our preload, which runs isolated in every frame and reports trusted events only; the
 * frame is `senderFrame`, never something the message says. `focusedFrame` would not do: an ad can
 * call `window.focus()`.
 *
 * As in Chromium, a press counts for the frame that got it, the frames around that one, and frames
 * of its origin. It admits one opening, whichever way that leaves the page.
 */

export const GUEST_PRESS_CHANNEL = 'hermes:preview-guest-press'
export const GUEST_SPEND_CHANNEL = 'hermes:preview-guest-spend-press'

/** Chromium's own transient-activation lifetime: sites fetch a token before opening the popup. */
export const GESTURE_LIFE_MS = 5_000

const OPAQUE = 'null'

interface PressedFrame {
  id: number
  link?: string
  origin: string
  /** Frame id to origin, for the pressed frame and every frame around it. */
  party: Map<number, string>
}

export interface PreviewGesture {
  /** Spend the press on a window request. A refusal spends nothing, so an ad cannot use it up. */
  takeForRequest: (request: { referrer?: { url?: string }; url: string }) => boolean
}

interface KeyInput {
  alt?: boolean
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

function describeFrame(frame: WebFrameMain, link: unknown): PressedFrame {
  const party = new Map<number, string>()

  for (let at: null | WebFrameMain = frame; at; at = at.parent) {
    party.set(at.frameTreeNodeId, at.origin)
  }

  return { id: frame.frameTreeNodeId, origin: frame.origin, party, ...(typeof link === 'string' && { link }) }
}

export function watchPreviewGesture(contents: WebContents): PreviewGesture {
  let expires = 0
  let pressed: null | PressedFrame = null

  const live = () => Date.now() < expires

  const clear = () => {
    expires = 0
    pressed = null
  }

  const press = () => {
    expires = Date.now() + GESTURE_LIFE_MS
    pressed = null
  }

  // A release extends its own press, and never revives a spent one.
  const release = () => {
    if (expires) {
      expires = Date.now() + GESTURE_LIFE_MS
    }
  }

  contents.on('before-mouse-event', (_event, { button, type }) => {
    if (button !== 'left' && button !== 'middle') {
      return
    }

    if (type === 'mouseDown') {
      press()
    } else if (type === 'mouseUp') {
      release()
    }
  })
  contents.on('before-input-event', (_event, input) => {
    if (input.type === 'keyUp') {
      release()
    } else if (isActivatingKey(input)) {
      press()
    }
  })
  // A touchscreen tap never becomes a browser-side mouse event.
  contents.on('input-event', (_event, input) => {
    if (input.type === 'gestureTap') {
      press()
    }
  })

  contents.ipc.on(GUEST_PRESS_CHANNEL, ({ senderFrame }, kind: unknown, link: unknown) => {
    // Input reaches main before the page, so a report with no press behind it is stale.
    if (!live() || !senderFrame) {
      return
    }

    // A pointer press names its frame; the click or key that follows may only fill in what is missing.
    if (!pressed || kind === 'pointerdown' || pressed.id === senderFrame.frameTreeNodeId) {
      pressed = describeFrame(senderFrame, link)
    }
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
      // No frame reported the press (scripts are off there, or the page rewrote itself): only a page
      // with a single party in it leaves no doubt.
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

  return {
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
