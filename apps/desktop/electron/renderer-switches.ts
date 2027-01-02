/** Chromium switches every renderer runs under. Call before `app` is ready. */
export function applyRendererSwitches(commandLine: { appendSwitch(name: string, value?: string): void }): void {
  // Keep the renderer's PROCESS priority normal while its windows are hidden —
  // a deprioritized renderer streams a live answer visibly slower once the
  // window is minimized. This switch only affects scheduling priority; it does
  // not exempt timers from throttling and costs nothing at idle.
  //
  // The timer/rAF throttling story is deliberately NOT handled here anymore.
  // The old process-wide `disable-background-timer-throttling` /
  // `disable-backgrounding-occluded-windows` switches (plus a static
  // `backgroundThrottling: false` on every chat window) pinned every renderer's
  // `document.visibilityState` to 'visible' forever — which silently turned all
  // the renderer's visibility-gated backstop polls and clock ticks into
  // always-on timers. A completely idle, minimized Hermes burned ~20% CPU
  // around the clock. Throttling is now a runtime dial scoped to streaming:
  // see createStreamThrottle() — visible chat windows are unthrottled while any
  // turn is in flight, including blurred or occluded windows. Hidden/minimized
  // windows retain default throttling unless bounded native work holds them awake.
  // All windows return to default throttling once the work settles.
  commandLine.appendSwitch('disable-renderer-backgrounding')

  // A sandboxed frame (an MCP App, an HTML preview) could otherwise put data in the hostname of a
  // `<link rel="dns-prefetch">` and have it looked up: no page policy covers that. Measured in
  // Electron 44. Only a speculative lookup hint is lost.
  commandLine.appendSwitch('blink-settings', 'dnsPrefetchingEnabled=false')
}
