import { browserUiScale } from '@/lib/browser-zoom'
import type { ChatOverlay, ChatOverlayActivity } from '@/lib/chat-overlay'

import { focusEditorWithCaret } from '../composer/focus'
import { RICH_INPUT_SLOT } from '../composer/rich-editor'

import { measureOverlay } from './geometry'
import { playTextEffect } from './text-effect'

export interface OverlayElements {
  bounds: HTMLElement
  dock: HTMLElement
  input: HTMLElement
  surface: HTMLElement
}

/** The layer measures only the latest pointer position, once for all its overlays. */
export function overlayActions(elements: OverlayElements) {
  const { bounds, dock, surface } = elements
  const editor = () => dock.querySelector<HTMLElement>(`[data-slot="${RICH_INPUT_SLOT}"]`)
  const listeners = new Set<(activity: ChatOverlayActivity) => void>()
  let controller: AbortController | undefined
  let frame: number | undefined
  let x = 0
  let y = 0

  function emit(activity: ChatOverlayActivity) {
    for (const listener of [...listeners]) {
      if (!listeners.has(listener)) {
        continue
      }
      try {
        listener({ ...activity })
      } catch (error) {
        console.error('[plugins] chat overlay listener failed', error)
      }
    }
  }

  function cancelMove() {
    if (frame !== undefined) {
      cancelAnimationFrame(frame)
      frame = undefined
    }
  }

  function flushMove() {
    frame = undefined
    const rect = bounds.getBoundingClientRect()
    const scale = browserUiScale(bounds, rect)
    emit({ type: 'pointer', x: (x - rect.left) / scale, y: (y - rect.top) / scale })
  }

  function listen() {
    controller = new AbortController()
    const options = { signal: controller.signal, passive: true }
    dock.addEventListener(
      'input',
      event => {
        if (event.target === editor()) {
          emit({ type: 'input' })
        }
      },
      options
    )
    surface.addEventListener(
      'pointerleave',
      () => {
        cancelMove()
        emit({ type: 'leave' })
      },
      options
    )
    surface.addEventListener(
      'pointermove',
      event => {
        x = event.clientX
        y = event.clientY
        frame ??= requestAnimationFrame(flushMove)
      },
      options
    )
  }

  const subscribe: ChatOverlay['onActivity'] = listener => {
    if (!listeners.size) {
      listen()
    }
    // A callback can be subscribed by more than one contribution.
    const notify = (activity: ChatOverlayActivity) => listener(activity)
    listeners.add(notify)
    return () => {
      listeners.delete(notify)
      if (!listeners.size) {
        controller?.abort()
        cancelMove()
      }
    }
  }

  return () => overlayOwner(elements, editor, subscribe)
}

/** A registration owns only its own subscriptions and its most recent effect. */
function overlayOwner(
  { bounds, dock, input, surface }: OverlayElements,
  editor: () => HTMLElement | null,
  subscribe: ChatOverlay['onActivity']
) {
  const subscriptions = new Set<() => void>()
  let cancel: (() => void) | undefined
  let scattering = false
  let active = true
  const actions: Pick<ChatOverlay, 'onActivity' | 'focusComposer' | 'playTextEffect'> = {
    focusComposer() {
      if (active) {
        const target = editor()
        if (target && target.getAttribute('aria-disabled') !== 'true') {
          focusEditorWithCaret(target)
        }
      }
    },
    onActivity(listener) {
      if (!active) {
        return () => {}
      }
      const unsubscribe = subscribe(listener)
      const off = () => {
        unsubscribe()
        subscriptions.delete(off)
      }
      subscriptions.add(off)
      return off
    },
    playTextEffect(options) {
      if (!active) {
        return () => {}
      }
      cancel?.()
      scattering = options.mode === 'scatter'
      const floor = scattering ? measureOverlay(bounds, dock, input)?.composer.top : undefined
      cancel = playTextEffect(surface, options, floor)
      return cancel
    }
  }
  return {
    actions,
    cancelScatter() {
      if (scattering) {
        cancel?.()
      }
    },
    mount() {
      active = true
      return () => {
        active = false
        cancel?.()
        for (const off of subscriptions) {
          off()
        }
      }
    }
  }
}

/** Reserves are alternatives, not stacked rows. Never publish on the document. */
export function overlayClearance(bounds: HTMLElement) {
  const requests = new Map<symbol, number>()
  function publish() {
    const pixels = Math.max(0, ...requests.values())
    if (pixels) {
      bounds.style.setProperty('--chat-overlay-clearance', `${pixels}px`)
    } else {
      bounds.style.removeProperty('--chat-overlay-clearance')
    }
  }
  return (pixels: number) => {
    if (!Number.isFinite(pixels) || pixels <= 0) {
      return () => {}
    }
    const id = Symbol()
    requests.set(id, Math.min(120, pixels))
    publish()
    return () => {
      requests.delete(id)
      publish()
    }
  }
}
