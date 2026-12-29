import { atom } from 'nanostores'

/** Minimum drop (in visible-viewport CSS px, before pinch zoom and Hermes' UI
 *  scale) from the width's unfocused baseline to treat a viewport shrink while
 *  focused in a text field as a raised virtual keyboard — safely above mobile URL-bar jitter (~56–90px) and below the
 *  smallest phone/tablet on-screen keyboard (~220px). */
const VIRTUAL_KEYBOARD_DROP_MIN_PX = 140

/** Maximum height shrink while unfocused that still counts as mobile URL-bar
 *  chrome rather than a desktop window resize. */
const URL_BAR_JITTER_MAX_PX = 100

/** Mirrors `SHORT_QUERY = '(max-height: 30rem)'` in `app/redesign/breakpoints.ts`
 *  so browsers whose virtual keyboard shrinks `visualViewport` without changing
 *  the CSS layout viewport apply the same short-viewport rhythm. */
const SHORT_VIEWPORT_REM = 30

const NON_KEYBOARD_INPUT_TYPES = new Set([
  'button',
  'checkbox',
  'color',
  'file',
  'hidden',
  'image',
  'radio',
  'range',
  'reset',
  'submit'
])

/** True while a browser virtual keyboard is inferred open (focus in text entry
 *  + visible viewport dropped past URL-bar jitter). */
export const $virtualKeyboardOpen = atom(false)

/** True while the unzoomed visible viewport height is at or below 30rem. */
export const $browserShortViewport = atom(false)

/** Quiet time after the last visible-viewport resize before the keyboard counts as gone. */
const KEYBOARD_CLOSE_SETTLE_MS = 80

/** Longest wait when closing the keyboard moves nothing (a floating or hardware keyboard). */
const KEYBOARD_CLOSE_MAX_WAIT_MS = 500

/** Close the software keyboard and run `callback` once the visible area has stopped growing, or at
 *  once when no keyboard is up. For a surface that takes focus from the text field and is anchored
 *  to something the keyboard pushed up: opened first, it moves away from under the finger as the
 *  keyboard leaves. Returns a cancel. */
export function afterVirtualKeyboardCloses(callback: () => void): () => void {
  const viewport = window.visualViewport
  const field = document.activeElement

  if (!$virtualKeyboardOpen.get() || !viewport || !(field instanceof HTMLElement)) {
    callback()

    return () => {}
  }

  let timer = 0

  const cancel = () => {
    window.clearTimeout(timer)
    viewport.removeEventListener('resize', onResize)
  }

  const settleIn = (ms: number) => {
    window.clearTimeout(timer)
    timer = window.setTimeout(() => {
      cancel()
      callback()
    }, ms)
  }

  const onResize = () => settleIn(KEYBOARD_CLOSE_SETTLE_MS)

  viewport.addEventListener('resize', onResize)
  settleIn(KEYBOARD_CLOSE_MAX_WAIT_MS)
  field.blur()

  return cancel
}

interface BaselineState {
  height: number
  width: number
}

function isContentEditableElement(el: HTMLElement): boolean {
  if (el.isContentEditable) {
    return true
  }

  const host = el.closest('[contenteditable]')

  if (!host) {
    return false
  }

  const attr = host.getAttribute('contenteditable')?.toLowerCase()

  return attr === '' || attr === 'true' || attr === 'plaintext-only'
}

/** True when `target` is a text-entry control that summons a software keyboard. */
function isTextEntryTarget(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) {
    return false
  }

  if (target instanceof HTMLTextAreaElement) {
    return !target.readOnly && !target.disabled
  }

  if (target instanceof HTMLInputElement) {
    return !target.readOnly && !target.disabled && !NON_KEYBOARD_INPUT_TYPES.has(target.type.toLowerCase())
  }

  return isContentEditableElement(target)
}

function resolveShortThresholdPx(docEl: HTMLElement): number {
  const rootFontSize = Number.parseFloat(getComputedStyle(docEl).fontSize) || 16

  return SHORT_VIEWPORT_REM * rootFontSize
}

/** True on phones and tablets (including tablets paired with a mouse/trackpad via `any-pointer: coarse`
 *  or `maxTouchPoints`), false on non-touch desktop monitors where a `resizes-content` height shrink
 *  with an auto-focused composer is a window drag or DevTools dock rather than a software keyboard.
 *  Touch laptops count too, so a vertical window shrink there with a text field focused reads as a
 *  keyboard: the two give the same measurements, and leaving them out would leave out mouse-paired
 *  tablets as well. */
function hasTouchCapableDisplay(): boolean {
  if (typeof navigator !== 'undefined' && navigator.maxTouchPoints > 0) {
    return true
  }

  return typeof window !== 'undefined' && Boolean(window.matchMedia?.('(any-pointer: coarse)').matches)
}

function nextBaseline(
  baseline: BaselineState,
  opts: {
    currentWidth: number
    layoutMatchesVisual: boolean
    textFocused: boolean
    visibleHeight: number
  }
): BaselineState {
  if (baseline.height <= 0 || Math.abs(opts.currentWidth - baseline.width) > 2) {
    return { height: opts.visibleHeight, width: opts.currentWidth }
  }

  // A taller visible area is never a raised keyboard, focused or not. Raising the baseline here is
  // what recovers it after a rotation with the keyboard up stored a keyboard-shrunk height.
  if (opts.visibleHeight > baseline.height) {
    return { height: opts.visibleHeight, width: opts.currentWidth }
  }

  if (opts.textFocused) {
    return baseline
  }

  if (opts.layoutMatchesVisual && baseline.height - opts.visibleHeight > URL_BAR_JITTER_MAX_PX) {
    return { height: opts.visibleHeight, width: opts.currentWidth }
  }

  return baseline
}

/** Fit the browser app to the visible area when a keyboard leaves layout height
 * unchanged, and publish cross-browser `data-virtual-keyboard="open"` and
 * `data-viewport-short` signals on `<html>` across both `resizes-content` and
 * `resizes-visual` browsers. `interactive-widget=resizes-content` handles
 * supporting browsers; VisualViewport covers the others. Pan/zoom stays with
 * the browser: a pinch must not turn its smaller visible area into a smaller
 * application layout.
 */
export function installBrowserViewport(): () => void {
  const viewport = window.visualViewport
  const root = document.getElementById('root')
  const docEl = document.documentElement

  if (!viewport || !root || docEl.dataset.hermesDesktopHost !== 'browser') {
    return () => {}
  }

  let frame = 0
  let unzoomedTop = 0
  let baseline: BaselineState = { height: 0, width: Math.round(window.innerWidth) }

  const resetRootGeometry = () => {
    root.removeAttribute('data-browser-viewport')
    root.style.removeProperty('--browser-viewport-height')
    root.style.removeProperty('--browser-viewport-top')
  }

  const syncSignals = (keyboardOpen: boolean, shortViewport: boolean) => {
    if (keyboardOpen) {
      docEl.setAttribute('data-virtual-keyboard', 'open')
    } else {
      docEl.removeAttribute('data-virtual-keyboard')
    }

    docEl.toggleAttribute('data-viewport-short', shortViewport)

    if ($virtualKeyboardOpen.get() !== keyboardOpen) {
      $virtualKeyboardOpen.set(keyboardOpen)
    }

    if ($browserShortViewport.get() !== shortViewport) {
      $browserShortViewport.set(shortViewport)
    }
  }

  const update = () => {
    frame = 0

    // Remove pinch magnification from the height, so opening/closing the
    // keyboard still updates available space while zoomed. No focus(),
    // scrollIntoView(), or browser zoom changes here.
    const height = viewport.height * viewport.scale

    if (!Number.isFinite(height) || height <= 0) {
      return
    }

    // Hermes' UI scale is CSS zoom on <html>, separate from pinch zoom.
    const zoom = Number.parseFloat(getComputedStyle(docEl).zoom) || 1
    const effectiveHeight = height / zoom
    const layoutMatchesVisual = Math.abs(viewport.height - window.innerHeight) < 1
    const textFocused = isTextEntryTarget(document.activeElement)

    // Keyboards and URL bars are sized in the browser's pixels, which the UI scale doesn't change:
    // the baseline and the drop stay in them, so 175% still sees a 220px keyboard as one.
    baseline = nextBaseline(baseline, {
      currentWidth: Math.round(window.innerWidth),
      layoutMatchesVisual,
      textFocused,
      visibleHeight: height
    })

    // Publish virtual-keyboard and short-viewport signals before the geometry
    // early return below so `resizes-content` Android browsers (where layout
    // and visual heights shrink together) and focus-zoomed iOS Safari both
    // report keyboard/short state reliably, without false-triggering on
    // non-touch desktop window resizes while the composer is auto-focused.
    const drop = baseline.height - height
    // A keyboard laid over the page leaves less visible height than layout height once pinch is taken
    // out; a pinch alone doesn't, so a pinch-zoomed desktop window still needs a touch display here.
    const keyboardOverLayout = window.innerHeight - height >= 1
    const canInferKeyboard = keyboardOverLayout || hasTouchCapableDisplay()
    const keyboardOpen = textFocused && canInferKeyboard && drop >= VIRTUAL_KEYBOARD_DROP_MIN_PX
    const shortViewport = effectiveHeight <= resolveShortThresholdPx(docEl)
    syncSignals(keyboardOpen, shortViewport)

    // iOS Safari reports the visible area as innerHeight, zoomed or not, and
    // scrolls the focused field into view itself. Fitting the shell under that
    // scroll would shrink the app out of the visible area.
    if (layoutMatchesVisual) {
      unzoomedTop = 0
      resetRootGeometry()

      return
    }

    // Offset during a pinch belongs to the user's pan, not the app shell.
    if (Math.abs(viewport.scale - 1) < 0.01) {
      unzoomedTop = Math.max(0, viewport.offsetTop)
    }

    const top = Math.min(unzoomedTop, Math.max(0, window.innerHeight - height))

    if (Math.abs(height - window.innerHeight) < 1 && top < 1) {
      unzoomedTop = 0
      resetRootGeometry()

      return
    }

    root.style.setProperty('--browser-viewport-height', `${effectiveHeight}px`)
    root.style.setProperty('--browser-viewport-top', `${top / zoom}px`)
    root.setAttribute('data-browser-viewport', '')
  }

  const schedule = () => {
    if (!frame) {
      frame = requestAnimationFrame(update)
    }
  }

  viewport.addEventListener('resize', schedule)
  viewport.addEventListener('scroll', schedule)
  window.addEventListener('resize', schedule)
  document.addEventListener('focusin', schedule)
  document.addEventListener('focusout', schedule)
  update()

  return () => {
    cancelAnimationFrame(frame)
    viewport.removeEventListener('resize', schedule)
    viewport.removeEventListener('scroll', schedule)
    window.removeEventListener('resize', schedule)
    document.removeEventListener('focusin', schedule)
    document.removeEventListener('focusout', schedule)
    resetRootGeometry()
    syncSignals(false, false)
  }
}
