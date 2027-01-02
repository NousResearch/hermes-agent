import type { WebContents, WebFrameMain } from 'electron'

import { isPreviewGuestSession } from './preview-guest-throttle'

/** A frame's page can be busy or hung; the read must not wait for it. */
const FRAME_TIMEOUT_MS = 2_000

interface FrameStep {
  at: number
  of: number
}

function frameAt(top: WebFrameMain, steps: FrameStep[]): null | WebFrameMain {
  let frame = top

  for (const { at, of } of steps) {
    // `of` is how many frames the page counted. Another number here means the
    // two lists do not line up, and the index could name the wrong frame.
    const children = frame.frames

    if (children.length !== of || !children[at]) {
      return null
    }

    frame = children[at]
  }

  return frame
}

/** The preview guest itself. Only the window that owns it may reach into its page. */
export function requirePreviewGuest(owner: WebContents, guest: undefined | WebContents): WebContents {
  if (
    !guest ||
    guest.isDestroyed() ||
    guest.getType() !== 'webview' ||
    guest.hostWebContents !== owner ||
    !isPreviewGuestSession(guest.session)
  ) {
    throw new Error('Preview guest does not belong to this window')
  }

  return guest
}

/**
 * Run the page reader's script in one embedded frame of a preview guest, which
 * the embedding window cannot reach itself when the frame is another site's.
 * Only the window that owns the guest may ask.
 */
export async function readPreviewGuestFrame(
  owner: WebContents,
  candidate: undefined | WebContents,
  steps: unknown,
  code: unknown
): Promise<null | { parts: unknown; site: string }> {
  const guest = requirePreviewGuest(owner, candidate)

  if (typeof code !== 'string' || !Array.isArray(steps) || !steps.length) {
    throw new Error('Invalid preview frame request')
  }

  const frame = frameAt(guest.mainFrame, steps as FrameStep[])

  if (!frame) {
    return null
  }

  let timer: NodeJS.Timeout | undefined
  const late = new Promise<null>(resolve => (timer = setTimeout(() => resolve(null), FRAME_TIMEOUT_MS)))
  // Named before the script runs, so the text cannot be put under the name of
  // a site the frame moved to meanwhile.
  const site = frame.origin === 'null' ? '' : frame.origin

  try {
    const parts = await Promise.race([frame.executeJavaScript(code), late])

    return parts && !frame.isDestroyed() && (frame.origin === 'null' ? '' : frame.origin) === site
      ? { parts, site }
      : null
  } finally {
    clearTimeout(timer)
  }
}
