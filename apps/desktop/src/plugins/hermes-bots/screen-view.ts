/**
 * How this device views and drives a bot screen, apart from the stream itself (screen-pane.tsx):
 *
 * - `useScreenTouchControls`: the phone keyboard (a hidden textarea, screen-keyboard.ts), touchpad mode
 *   (screen-touchpad.ts) and Fit resolution (noVNC's resizeSession: the remote desktop takes this view's size while
 *   this viewer holds control; the gateway gives it its size back on hand back), with the choices kept per device.
 * - `useScreenFullscreen`: the pane covering the window, in the browser's own full screen where it allows.
 */

import { type RefObject, useCallback, useEffect, useRef, useState } from 'react'

import { bindPhoneKeyboard, type SendKey } from './screen-keyboard'
import { bindTouchpad } from './screen-touchpad'

/** The noVNC client as these controls drive it. */
export type ControlledRfb = {
  focusOnClick: boolean
  resizeSession: boolean
  sendKey: SendKey
  showDotCursor: boolean
  viewOnly: boolean
}

/** The phone keyboard and touchpad controls are offered on touch-capable devices only. */
export function hasTouchInput(): boolean {
  return typeof navigator !== 'undefined' && (navigator.maxTouchPoints ?? 0) > 0
}

/** Touch is the primary pointer: a phone or a tablet, not a touch laptop that also has a trackpad. */
function touchIsPrimary(): boolean {
  return typeof window !== 'undefined' && Boolean(window.matchMedia?.('(pointer: coarse)').matches)
}

function readChoice(key: string, on: string, off: string): boolean | null {
  try {
    const stored = globalThis.localStorage?.getItem(key)

    return stored === on ? true : stored === off ? false : null
  } catch {
    return null // storage blocked: this device's default
  }
}

function writeChoice(key: string, value: string): void {
  try {
    globalThis.localStorage?.setItem(key, value)
  } catch {
    // storage blocked: the choice lasts until the pane closes
  }
}

const TOUCH_MODE_KEY = 'hermes.botScreen.touchMode'
const FIT_KEY = 'hermes.botScreen.fitResolution'

/** Touchpad mode unless this device chose direct touch; it is the default where touch is the primary pointer,
 *  since direct touch on a phone-sized view of a desktop rarely lands where it was meant. */
const readTouchpad = () => readChoice(TOUCH_MODE_KEY, 'touchpad', 'direct') ?? touchIsPrimary()

/** Fit the remote desktop to this view while holding control, unless this device chose otherwise. On by default
 *  where touch is the primary pointer: a desktop scaled down to a phone is unreadable, one sized for it is not. */
const readFit = () => readChoice(FIT_KEY, '1', '0') ?? touchIsPrimary()

export function useScreenTouchControls({
  canvasHost,
  holding,
  live,
  rfb
}: {
  canvasHost: RefObject<HTMLDivElement | null>
  holding: boolean
  live: boolean
  rfb: RefObject<ControlledRfb | null>
}) {
  const [touchInput] = useState(hasTouchInput)
  const [touchpad, setTouchpad] = useState(readTouchpad)
  const [fit, setFit] = useState(readFit)
  const keyboardInput = useRef<HTMLTextAreaElement | null>(null)
  const keyboardUnbind = useRef<(() => void) | null>(null)
  // noVNC moves focus to its canvas on every click or tap, which closes the phone keyboard. While that
  // keyboard is open, or the touchpad drives the pointer (the stage's rendered data-touchpad), the canvas
  // leaves focus where it is.
  const keyboardOpen = useRef(false)

  const syncCanvasFocus = useCallback(() => {
    if (rfb.current) {
      const touchpadOn = canvasHost.current?.hasAttribute('data-touchpad') ?? false
      rfb.current.focusOnClick = !keyboardOpen.current && !touchpadOn
    }
  }, [canvasHost, rfb])

  // The callback ref binds the phone keyboard to whichever client is current when a key arrives.
  const keyboardRef = useCallback(
    (el: HTMLTextAreaElement | null) => {
      keyboardUnbind.current?.()
      keyboardUnbind.current = null
      keyboardInput.current = el

      if (!el) {
        return
      }

      const offKeys = bindPhoneKeyboard(el, (keysym, code, down) => {
        const client = rfb.current

        if (client && !client.viewOnly) {
          client.sendKey(keysym, code, down)
        }
      })

      const onFocus = () => {
        keyboardOpen.current = true
        syncCanvasFocus()
      }

      const onBlur = () => {
        keyboardOpen.current = false
        syncCanvasFocus()
      }

      el.addEventListener('focus', onFocus)
      el.addEventListener('blur', onBlur)
      keyboardUnbind.current = () => {
        offKeys()
        el.removeEventListener('focus', onFocus)
        el.removeEventListener('blur', onBlur)
        keyboardOpen.current = false
        syncCanvasFocus()
      }
    },
    [rfb, syncCanvasFocus]
  )

  const openKeyboard = useCallback(() => {
    const el = keyboardInput.current

    // Blur first: a textarea whose keyboard was dismissed keeps focus, and focusing it again would not
    // bring the keyboard back. Both run inside the tap, which is what lets the browser open it.
    el?.blur()
    el?.focus({ preventScroll: true })
  }, [])

  // Handing control back puts the phone keyboard away.
  useEffect(() => {
    if (!holding) {
      keyboardInput.current?.blur()
    }
  }, [holding])

  const toggleTouchpad = useCallback(() => {
    setTouchpad(on => {
      writeChoice(TOUCH_MODE_KEY, on ? 'direct' : 'touchpad')

      return !on
    })
  }, [])

  const toggleFit = useCallback(() => {
    setFit(on => {
      writeChoice(FIT_KEY, on ? '0' : '1')

      return !on
    })
  }, [])

  const touchpadActive = touchInput && touchpad && holding && live

  useEffect(() => {
    const container = canvasHost.current

    if (!touchpadActive || !container) {
      return
    }

    // The stage already carries data-touchpad here, and no longer does when the cleanup runs.
    syncCanvasFocus()
    const client = rfb.current

    if (client) {
      // A dot where the remote cursor is invisible, so the touchpad's pointer is always findable.
      client.showDotCursor = true
    }

    const off = bindTouchpad(container, () => container.querySelector('canvas'))

    return () => {
      off()
      syncCanvasFocus()

      if (client) {
        client.showDotCursor = false
      }
    }
  }, [canvasHost, rfb, syncCanvasFocus, touchpadActive])

  // Dynamic resolution: while this viewer holds control, the remote desktop takes this view's size (noVNC asks for
  // it now and on every resize; the bridge passes the holder's request alone). Handing back stops asking, and the
  // gateway gives the desktop its size from before the takeover back. A server that cannot resize refuses, and the
  // view keeps scaling the desktop to fit.
  const fitActive = fit && holding && live

  useEffect(() => {
    const client = rfb.current

    if (!client) {
      return
    }

    client.resizeSession = false

    if (!fitActive) {
      return
    }

    // noVNC asks for the size the moment resizeSession turns on, and not at all while it is view-only. Control is
    // lifted (viewOnly off) by another effect of the same commit, so this turns on after the commit's effects.
    const turnOn = setTimeout(() => {
      client.resizeSession = true
    }, 0)

    return () => clearTimeout(turnOn)
  }, [fitActive, rfb])

  return {
    fit,
    keyboardRef,
    openKeyboard,
    syncCanvasFocus,
    toggleFit,
    toggleTouchpad,
    touchInput,
    touchpad,
    touchpadActive
  }
}

/** The remote desktop's size as the stream shows it now: noVNC sizes its canvas to the framebuffer. Fit
 *  resolution (or the screen's owner) can change it after the status that names the screen was read. */
export function useStreamSize(canvasHost: RefObject<HTMLDivElement | null>, live: boolean): null | string {
  const [size, setSize] = useState<null | string>(null)

  useEffect(() => {
    const host = canvasHost.current

    if (!live || !host) {
      setSize(null)

      return
    }

    let watched: HTMLCanvasElement | null = null

    const read = () => {
      const canvas = host.querySelector('canvas')

      if (canvas && canvas.width > 0 && canvas.height > 0) {
        setSize(`${canvas.width}x${canvas.height}`)
      }
    }

    const dimensions = new MutationObserver(read)

    // noVNC may put a new canvas in on a reconnect: follow whichever one is there.
    const follow = () => {
      const canvas = host.querySelector('canvas')

      if (canvas && canvas !== watched) {
        dimensions.disconnect()
        dimensions.observe(canvas, { attributeFilter: ['height', 'width'], attributes: true })
        watched = canvas
      }

      read()
    }

    const children = new MutationObserver(follow)
    children.observe(host, { childList: true, subtree: true })
    follow()

    return () => {
      children.disconnect()
      dimensions.disconnect()
    }
  }, [canvasHost, live])

  return size
}

/** The top layer: above every stacking context and out of any clipping or transformed ancestor. */
function liftToTopLayer(el: HTMLElement): void {
  try {
    if (el.isConnected && !el.matches(':popover-open')) {
      el.setAttribute('popover', 'manual')
      el.showPopover()
    }
  } catch {
    el.removeAttribute('popover') // no popover support: the fixed layout alone covers the window
  }
}

/** Give the browser's full screen back, when this element has it. */
function leaveBrowserFullscreen(el: HTMLElement): void {
  const doc = el.ownerDocument

  if (doc.fullscreenElement === el) {
    doc.exitFullscreen?.()?.catch(() => {})
  }
}

function dropFromTopLayer(el: HTMLElement): void {
  if (!el.hasAttribute('popover')) {
    return
  }

  try {
    el.hidePopover()
  } catch {
    // already hidden
  }

  el.removeAttribute('popover')
}

/** Full screen for the pane whose root takes `paneRoot`: the pane covers the window, and the browser's own full
 *  screen (no toolbars) is asked for inside the tap, the only time a browser grants it. Where an element cannot go
 *  full screen (iPhone Safari) the pane covers the window from the top layer instead. Leaving the browser's full
 *  screen (Escape, the back gesture) leaves the pane's too; leaving the pane's (its exit button, a stop, unmounting)
 *  gives the browser's back. A screen that stops (`running` false; undefined while its status loads) leaves full
 *  screen: nothing is left to show. The browser may answer the request late (after a permission prompt, say): an
 *  answer that comes after the pane left full screen is undone, not acted on. */
export function useScreenFullscreen(running: boolean | undefined) {
  const stopped = running === false
  const paneRoot = useRef<HTMLDivElement | null>(null)
  const [fullscreen, setFullscreen] = useState(false)
  // Whether the pane still wants full screen when the browser answers; every way out clears it.
  const wanted = useRef(false)

  const leaveFullscreen = useCallback(() => {
    wanted.current = false
    setFullscreen(false)
  }, [])

  const enterFullscreen = useCallback(() => {
    const el = paneRoot.current

    if (!el) {
      return
    }

    wanted.current = true
    setFullscreen(true)
    const request = el.requestFullscreen?.({ navigationUI: 'hide' })

    if (!request) {
      liftToTopLayer(el)

      return
    }

    request.then(
      () => {
        if (!wanted.current) {
          leaveBrowserFullscreen(el)
        }
      },
      () => {
        if (wanted.current) {
          liftToTopLayer(el)
        }
      }
    )
  }, [])

  useEffect(() => {
    const el = paneRoot.current
    const doc = el?.ownerDocument

    if (!fullscreen || !el || !doc) {
      return
    }

    let entered = doc.fullscreenElement === el

    const onChange = () => {
      if (doc.fullscreenElement === el) {
        entered = true
      } else if (entered) {
        leaveFullscreen()
      }
    }

    doc.addEventListener('fullscreenchange', onChange)

    return () => {
      doc.removeEventListener('fullscreenchange', onChange)
      leaveBrowserFullscreen(el)
      dropFromTopLayer(el)
    }
  }, [fullscreen, leaveFullscreen])

  useEffect(() => {
    if (stopped) {
      leaveFullscreen()
    }
  }, [leaveFullscreen, stopped])

  // A request still out when the pane goes away is undone when the browser answers.
  useEffect(
    () => () => {
      wanted.current = false
    },
    []
  )

  return { enterFullscreen, exitFullscreen: leaveFullscreen, fullscreen, paneRoot }
}
