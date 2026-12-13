import { browserUiScale } from '@/lib/browser-zoom'
import type { ChatOverlay } from '@/lib/chat-overlay'

import { RICH_INPUT_SLOT } from '../composer/rich-editor'

import { playTextEffect } from './text-effect'

export interface OverlayElements {
  bounds: HTMLElement
  dock: HTMLElement
  input: HTMLElement
  surface: HTMLElement
}

/** A registration owns only its own subscriptions and its most recent effect. */
export function overlayActions({ bounds, dock, surface }: OverlayElements) {
  const editor = () => dock.querySelector<HTMLElement>(`[data-slot="${RICH_INPUT_SLOT}"]`)
  const subscriptions = new Set<() => void>()
  let cancel: (() => void) | undefined
  let active = true
  const actions: Pick<ChatOverlay, 'onActivity' | 'focusComposer' | 'playTextEffect'> = {
    focusComposer() {
      if (active) {
        const target = editor()
        if (target && target.getAttribute('aria-disabled') !== 'true') {
          target.focus({ preventScroll: true })
        }
      }
    },
    onActivity(listener) {
      if (!active) {
        return () => {}
      }
      const controller = new AbortController()
      const options = { signal: controller.signal, passive: true }
      dock.addEventListener(
        'input',
        event => {
          if (event.target === editor()) {
            listener({ type: 'input' })
          }
        },
        options
      )
      surface.addEventListener('pointerleave', () => listener({ type: 'leave' }), options)
      surface.addEventListener(
        'pointermove',
        event => {
          const rect = bounds.getBoundingClientRect()
          const scale = browserUiScale(bounds, rect)
          listener({ type: 'pointer', x: (event.clientX - rect.left) / scale, y: (event.clientY - rect.top) / scale })
        },
        options
      )
      const off = () => {
        controller.abort()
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
      cancel = playTextEffect(surface, options)
      return cancel
    }
  }
  return {
    actions,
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
