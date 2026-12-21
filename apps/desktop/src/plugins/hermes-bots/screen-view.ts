/**
 * How this device views and drives a bot screen, apart from the stream itself (screen-pane.tsx):
 *
 * - `useScreenTouchControls`: the phone keyboard (a hidden textarea, screen-keyboard.ts), touchpad mode
 *   (screen-touchpad.ts) and Fit resolution, with the choices kept per device. With Fit resolution, while this
 *   viewer holds control, the remote desktop takes this view's shape at its own size (screen-novnc.ts), and the
 *   gateway gives it its size back on hand back. While holding, noVNC draws a dot where the remote cursor is
 *   invisible.
 * - `useScreenFullscreen`: the pane covering the window, in the browser's own full screen where it allows.
 * - `useScreenCursor`: noVNC's cursor on a touch device, kept to the pane.
 */

import { type RefObject, useCallback, useEffect, useMemo, useRef, useState } from 'react'

import { bindPhoneKeyboard, type SendKey } from './screen-keyboard'
import { fitSizer, overrideRemoteResize, parseSize, type Sizer, touchCursor } from './screen-novnc'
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
  geometry,
  holding,
  live,
  rfb
}: {
  canvasHost: RefObject<HTMLDivElement | null>
  /** The screen's own size (its status `geometry`), which Fit resolution keeps along one side. */
  geometry?: null | string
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
    const off = bindTouchpad(container, () => container.querySelector('canvas'))

    return () => {
      off()
      syncCanvasFocus()
    }
  }, [canvasHost, syncCanvasFocus, touchpadActive])

  // While this viewer drives the pointer, a dot shows where it is whenever the remote cursor is invisible (an empty
  // cursor image, or none sent yet): on a phone's touchpad, and on a desktop, whose own pointer noVNC replaces.
  const driving = holding && live

  useEffect(() => {
    const client = rfb.current

    if (!client || !driving) {
      return
    }

    client.showDotCursor = true

    return () => {
      client.showDotCursor = false
    }
  }, [driving, rfb])

  // Dynamic resolution: while this viewer holds control, the remote desktop takes this view's shape at its own size
  // (noVNC asks for it now and on every resize, and only when it differs; the bridge passes the holder's request
  // alone). Handing back stops asking, and the gateway gives the desktop its size from before the takeover back. A
  // server that cannot resize refuses, and the view keeps scaling the desktop to fit.
  const own = useMemo(() => parseSize(geometry), [geometry])

  const sizer = useMemo(
    (): null | Sizer =>
      fit && driving
        ? fitSizer(
            own,
            () => globalThis.devicePixelRatio || 1,
            () => keyboardOpen.current
          )
        : null,
    [driving, fit, own]
  )

  useEffect(() => {
    const client = rfb.current

    if (!client) {
      return
    }

    client.resizeSession = false

    if (!sizer) {
      return
    }

    const undo = overrideRemoteResize(client, sizer)

    // noVNC asks for the size the moment resizeSession turns on, and not at all while it is view-only. Control is
    // lifted (viewOnly off) by another effect of the same commit, so this turns on after the commit's effects.
    const turnOn = setTimeout(() => {
      client.resizeSession = true
    }, 0)

    return () => {
      clearTimeout(turnOn)
      undo()
    }
  }, [rfb, sizer])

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

/** noVNC's cursor on a touch device is a canvas on the page's body (screen-novnc.ts), drawn over everything, and
 *  the stream stays attached while the pane is hidden (an inactive tab stays mounted), so the cursor would stay over
 *  whatever replaces or covers the pane. It shows only while this viewer holds the screen (a watcher's touches and
 *  pointer drive nothing; the server draws the real cursor into the picture for it), while the pane is shown
 *  (`shown`: the active tab), in view, and not since left for a touch elsewhere. The next touch on the pane, or a
 *  pointer entering it, brings it back. In full screen, where the browser draws the pane alone, it moves into the
 *  pane. */
export function useScreenCursor({
  canvasHost,
  fullscreen,
  holding,
  live,
  paneRoot,
  rfb,
  shown
}: {
  canvasHost: RefObject<HTMLDivElement | null>
  fullscreen: boolean
  holding: boolean
  live: boolean
  paneRoot: RefObject<HTMLDivElement | null>
  rfb: RefObject<object | null>
  shown: boolean
}) {
  useEffect(() => {
    const host = canvasHost.current
    const root = paneRoot.current
    const canvas = live && rfb.current ? touchCursor(rfb.current) : null

    if (!host || !root || !canvas) {
      return
    }

    const doc = host.ownerDocument
    let inView = true
    let here = true

    const update = () => {
      canvas.style.display = holding && shown && inView && here ? '' : 'none'
    }

    const onPointer = (event: PointerEvent) => {
      const inside = event.target instanceof Node && root.contains(event.target)

      if (inside || event.type === 'pointerdown') {
        here = inside
        update()
      }
    }

    const options = { capture: true, passive: true }
    doc.addEventListener('pointerdown', onPointer, options)
    doc.addEventListener('pointerover', onPointer, options)
    const Observer = doc.defaultView?.IntersectionObserver

    const view = Observer
      ? new Observer(entries => {
          inView = entries.some(entry => entry.isIntersecting)
          update()
        })
      : null

    view?.observe(host)
    update()

    return () => {
      doc.removeEventListener('pointerdown', onPointer, options)
      doc.removeEventListener('pointerover', onPointer, options)
      view?.disconnect()
    }
  }, [canvasHost, holding, live, paneRoot, rfb, shown])

  useEffect(() => {
    const root = paneRoot.current
    const canvas = fullscreen && live && rfb.current ? touchCursor(rfb.current) : null
    const body = root?.ownerDocument.body

    if (!root || !body || !canvas || canvas.parentNode !== body) {
      return
    }

    root.append(canvas)

    return () => {
      if (canvas.parentNode === root) {
        body.append(canvas)
      }
    }
  }, [fullscreen, live, paneRoot, rfb])
}
