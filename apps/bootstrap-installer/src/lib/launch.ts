/*
 * Settling rules for the Launch button's IPC call. Pure (the invoke is passed
 * in), so tests-js exercises it without the Tauri API or nanostores, which
 * CI lanes that install only some workspaces (Termux) do not have.
 */

/**
 * Backstop for a launch invoke whose IPC response never arrives (#128804).
 *
 * The backend bounds its own work: the desktop-exe probe inside
 * `launch_hermes_desktop` runs on the blocking pool under a 30s deadline
 * (`EXE_PROBE_TIMEOUT` in src-tauri/src/bootstrap.rs) and returns a
 * specific, actionable error on every path. This backstop sits ABOVE that
 * deadline so the backend's message wins whenever its own timer works; it
 * only fires when the response itself is lost (the original hang), never
 * racing the backend's error off the screen.
 *
 * A retry after any failure is idempotent: the backend holds a one-shot
 * launch slot, so a second invoke while the first is still in flight is
 * refused with its own message instead of spawning a second Hermes.exe.
 */
export const LAUNCH_INVOKE_BACKSTOP_MS = 35_000

export const LAUNCH_TIMED_OUT_MESSAGE = 'The desktop launch request timed out. Please try Launch again.'

export async function settleLaunch(request: () => Promise<unknown>): Promise<void> {
  let backstop: ReturnType<typeof setTimeout> | undefined

  // Promise.race subscribes to both arms, so an invoke that rejects after the
  // backstop has fired is already handled; the race's verdict is the only one
  // the UI sees.
  try {
    await Promise.race([
      request(),
      new Promise<never>((_, reject) => {
        backstop = setTimeout(() => reject(new Error(LAUNCH_TIMED_OUT_MESSAGE)), LAUNCH_INVOKE_BACKSTOP_MS)
      })
    ])
  } finally {
    clearTimeout(backstop)
  }
}
