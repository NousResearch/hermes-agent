interface ActiveTerminalResizeOptions {
  fitOnActivate?: boolean
  onActivate: () => void
  onFit: () => void
}

/**
 * Observe one visible xterm host.
 *
 * Inactive terminals never call this helper, so their preserved DOM/PTY stays
 * mounted without paying for ResizeObserver delivery or FitAddon cost. The
 * first observer delivery is absorbed only when the activation frame already
 * fitted the same box: a terminal activated at 0×0 (hidden pane, display:none)
 * fitted nothing, so its first real box always fits. Later resize bursts are
 * coalesced to one fit per animation frame.
 */
export function observeActiveTerminalResize(
  host: HTMLElement,
  { fitOnActivate = true, onActivate, onFit }: ActiveTerminalResizeOptions
): () => void {
  let activated = false
  // The box activation fitted (0×0 when the pane was hidden). The initial
  // observer delivery repeats a fit only when it reports this same box.
  let activatedWidth = -1
  let activatedHeight = -1
  let frame = 0
  let initialResizeDelivered = false
  let stopped = false

  const scheduleFit = () => {
    if (!activated || stopped || frame !== 0) {
      return
    }

    frame = window.requestAnimationFrame(() => {
      frame = 0

      if (!stopped) {
        onFit()
      }
    })
  }

  const observer = new ResizeObserver(() => {
    // ResizeObserver's initial delivery is asynchronous in browsers and may
    // arrive before OR after the activation rAF. Ignore it only when activation
    // had no box to fit (it never ran) or already fitted this exact size.
    if (!initialResizeDelivered) {
      initialResizeDelivered = true

      if (!activated || (host.clientWidth === activatedWidth && host.clientHeight === activatedHeight)) {
        return
      }
    }

    scheduleFit()
  })

  observer.observe(host)

  frame = window.requestAnimationFrame(() => {
    frame = 0

    if (stopped) {
      return
    }

    activated = true
    activatedWidth = host.clientWidth
    activatedHeight = host.clientHeight

    if (fitOnActivate) {
      onFit()
    }

    onActivate()
  })

  return () => {
    stopped = true
    observer.disconnect()

    if (frame !== 0) {
      window.cancelAnimationFrame(frame)
      frame = 0
    }
  }
}
