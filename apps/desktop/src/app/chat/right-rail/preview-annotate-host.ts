/**
 * Drive the guest overlay and crop capture from the preview pane.
 * Overlay I/O only — stack/pack/flush live in lib/preview-annotate.
 */

import {
  ANNOTATE_CROP_PAD,
  annotateInPageSource,
  type AnnotatePageEvent,
  type AnnotatePin,
  type AnnotatePinChrome
} from '@/lib/preview-annotate'

import {
  type PreviewDriveGuest,
  runPreviewGuestScript,
  withPreviewDeadline,
  withPreviewGuestActivity
} from './preview-drive-channels'

export interface PreviewAnnotateGuest {
  capture?: (rect: { height: number; width: number; x: number; y: number }, signal?: AbortSignal) => Promise<string>
  executeJavaScript: (code: string) => Promise<unknown>
  /** Only bounded capture work is awake; waiting for the next user pick is not. */
  withActivity: <T>(
    operation: (execute: PreviewAnnotateGuest['executeJavaScript']) => Promise<T>,
    signal?: AbortSignal
  ) => Promise<T>
}

/**
 * Electron's `<webview>.executeJavaScript` reads `this.getWebContentsId()`.
 * Pulling the method off the element and calling it unbound throws
 * "Cannot read properties of undefined (reading 'getWebContentsId')".
 */
export function bindPreviewExecuteJavaScript(webview: {
  executeJavaScript?: (code: string) => Promise<unknown>
}): (code: string) => Promise<unknown> {
  return code => {
    if (typeof webview.executeJavaScript !== 'function') {
      return Promise.reject(new Error('preview webview is not ready'))
    }

    return webview.executeJavaScript(code)
  }
}

export function createPreviewAnnotateGuest(webview: PreviewDriveGuest | null): null | PreviewAnnotateGuest {
  if (!webview?.executeJavaScript) {
    return null
  }

  return {
    capture: async (rect, signal) => {
      const webContentsId = webview.getWebContentsId?.()

      if (typeof webContentsId !== 'number') {
        throw new Error('preview guest has no webContents')
      }

      const viewport = (await runPreviewGuestScript(
        webview,
        '({ width: window.innerWidth, height: window.innerHeight })',
        signal
      )) as { height: number; width: number }
      signal?.throwIfAborted()
      const dataUrl = await window.hermesDesktop.capturePreview?.({ rect, viewport, webContentsId })

      if (!dataUrl) {
        throw new Error('preview capture is unavailable')
      }

      return dataUrl
    },
    executeJavaScript: bindPreviewExecuteJavaScript(webview),
    withActivity: (operation, signal) =>
      withPreviewGuestActivity(webview, () => operation(code => runPreviewGuestScript(webview, code, signal)), signal)
  }
}

const padRect = (rect: { height: number; width: number; x: number; y: number }) => ({
  height: rect.height + ANNOTATE_CROP_PAD * 2,
  width: rect.width + ANNOTATE_CROP_PAD * 2,
  x: Math.max(0, rect.x - ANNOTATE_CROP_PAD),
  y: Math.max(0, rect.y - ANNOTATE_CROP_PAD)
})

let nextOverlaySession = 0

/**
 * Build the guest install script by concatenation, never a template literal.
 * `annotateInPage.toString()` contains `${...}` (Vite leaves those in the
 * renderer). Wrapping that source in `` `...${source}...` `` evaluates those
 * interpolations in the host — `rect is not defined` — and Annotate looks
 * like a dead button.
 */
export function overlayInstallScript(source: string, session = ++nextOverlaySession): string {
  return (
    '(function(){' +
    `if ((window.__hermesAnnotateSession || 0) >= ${session}) return;` +
    `window.__hermesAnnotateSession = ${session};` +
    'if (window.__hermesAnnotate) window.__hermesAnnotate.teardown();' +
    'var api=' +
    source +
    ';window.__hermesAnnotate=api;api.install();})()'
  )
}

export async function installAnnotateOverlay(guest: PreviewAnnotateGuest, signal: AbortSignal): Promise<void> {
  signal.throwIfAborted()
  const session = ++nextOverlaySession

  const teardown = () => {
    void teardownAnnotateOverlay(guest, session).catch(() => undefined)
  }

  signal.addEventListener('abort', teardown, { once: true })

  try {
    await guest.executeJavaScript(overlayInstallScript(annotateInPageSource(), session))
    signal.throwIfAborted()
  } catch (error) {
    signal.removeEventListener('abort', teardown)
    // Navigation may commit between abort cleanup and the queued install.
    teardown()
    throw error
  }
}

async function teardownAnnotateOverlay(guest: PreviewAnnotateGuest, session: number): Promise<void> {
  await guest.executeJavaScript(`
    (function () {
      if ((window.__hermesAnnotateSession || 0) > ${session}) return;
      // Retain ownership even before installation, so a cancelled queued
      // script cannot resurrect its overlay or replace a newer session.
      window.__hermesAnnotateSession = ${session};
      if (window.__hermesAnnotate && window.__hermesAnnotate.teardown) {
        window.__hermesAnnotate.teardown();
      }
      window.__hermesAnnotate = null;
    })()
  `)
}

const isPlace = (rect: unknown): boolean =>
  ['height', 'width', 'x', 'y'].every(side => Number.isFinite((rect as null | Record<string, unknown>)?.[side]))

/** The next event, checked: the page's own script runs where it is made, so its
 *  shape is a claim. A pick without a place is `lost`; anything that is no event
 *  ends the session, since asking again would get the same answer at once. */
export async function waitAnnotateEvent(guest: PreviewAnnotateGuest): Promise<AnnotatePageEvent> {
  const event = (await guest.executeJavaScript(`
    window.__hermesAnnotate ? window.__hermesAnnotate.wait() : ({ type: 'end' })
  `)) as (AnnotatePageEvent & { rect?: unknown }) | null

  if (
    event?.type === 'pick-element' ||
    event?.type === 'pick-area' ||
    event?.type === 'reposition' ||
    event?.type === 'open-pin'
  ) {
    return isPlace(event.rect) ? event : { type: 'lost' }
  }

  return event?.type === 'end' || event?.type === 'lost' ? event : { failed: true, type: 'end' }
}

/** Draw the marks of the comments left on the page at `url`, and tell it nothing
 *  of those left on another but that there are any: it may be another site's.
 *  `keepDraft`: a comment is still being written, and is none of `pins`. */
export async function syncAnnotatePins(
  guest: PreviewAnnotateGuest,
  pins: readonly AnnotatePin[],
  url: string,
  keepDraft = false
): Promise<void> {
  const own = pins.filter(pin => samePage(pin.pageUrl, url))

  const chrome = own.map(({ anchor, identity = anchor, kind, number, page, rect }): AnnotatePinChrome => {
    const { inside, selector, text } = identity ?? {}

    return { inside, kind, number, off: anchor?.off, page, rect, selector, text }
  })

  // Another page can take over before this runs, and must not get them either.
  // With no mark left at all, nothing stays behind, also when comment mode is off.
  await guest.executeJavaScript(`
    (function () {
      ${own.length ? `if (!(${isAt(url)})) return;` : ''}
      if (window.__hermesAnnotate) {
        window.__hermesAnnotate.showPins(${JSON.stringify(chrome)}, ${keepDraft}, ${own.length < pins.length});
      } else if (${!pins.length}) {
        if (window.__hermesAnnotateBirths) window.__hermesAnnotateBirths.watch.disconnect();
        delete window.__hermesAnnotateBirths;
        delete window.__hermesAnnotatePins;
      }
    })()
  `)
}

/** Script that is true in the page at `url`, wherever in it the address points. */
function isAt(url: string): string {
  try {
    const at = new URL(url)

    return (['protocol', 'host', 'pathname', 'search'] as const)
      .map(part => `window.location.${part} === ${JSON.stringify(at[part])}`)
      .join(' && ')
  } catch {
    return 'false'
  }
}

/** The same page, wherever in it the address points. */
const samePage = (one: string, other: string): boolean =>
  one.replace(/#(?![!/]).*$/, '') === other.replace(/#(?![!/]).*$/, '')

export async function showAnnotateDraft(
  guest: PreviewAnnotateGuest,
  rect: AnnotatePinChrome['rect'],
  number: number
): Promise<void> {
  await guest.executeJavaScript(`
    window.__hermesAnnotate && window.__hermesAnnotate.showDraft(${JSON.stringify(rect)}, ${number})
  `)
}

export async function hideAnnotateDraft(guest: PreviewAnnotateGuest): Promise<void> {
  await guest.executeJavaScript(`
    window.__hermesAnnotate && window.__hermesAnnotate.hideDraft()
  `)
}

/** A picture of `rect`, with everything covered that the comment's text leaves
 *  out. Rejects unless the page said so before it was taken and again after. */
export async function captureAnnotateCrop(
  guest: PreviewAnnotateGuest,
  rect: AnnotatePinChrome['rect'],
  lifetime?: AbortSignal
): Promise<string> {
  if (!guest.capture) {
    throw new Error('preview capture is unavailable')
  }

  // Keep both paint frames, capturePage and cleanup inside one bounded lease.
  // Waiting for the next user pick must not hold this lease.
  return withPreviewDeadline(async signal => {
    const cleanup = 'window.__hermesAnnotate ? window.__hermesAnnotate.endCapture() : false'

    try {
      return await guest.withActivity(async execute => {
        let picture = ''
        let kept: unknown = false

        try {
          const ready = await execute('window.__hermesAnnotate ? window.__hermesAnnotate.beginCapture() : false')
          signal.throwIfAborted()

          if (ready === true) {
            picture = await guest.capture!(padRect(rect), signal)
          }
        } finally {
          if (!signal.aborted) {
            kept = await execute(cleanup).catch(() => false)
          }
        }

        if (!picture || kept !== true) {
          throw new Error('the page could not be covered for a picture')
        }

        return picture
      }, signal)
    } finally {
      // A deadline can interrupt native capture before its promise settles.
      // Restore chrome without acquiring another lease. Stop/navigation already
      // tears down the overlay, so never dress a replacement annotation session.
      if (signal.aborted && !lifetime?.aborted) {
        void guest.executeJavaScript(cleanup).catch(() => undefined)
      }
    }
  }, lifetime)
}
