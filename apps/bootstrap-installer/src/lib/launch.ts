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

/**
 * How long Setup may stay open after the backend reported a successful launch.
 * The backend exits the installer ~150ms after spawning the desktop
 * (`launch_hermes_desktop` -> `app.exit(0)`), so reaching this deadline means
 * the exit did not happen and the window would otherwise sit on a disabled
 * "Launching" button forever.
 */
export const LAUNCH_EXIT_GRACE_MS = 10_000

/** A launch the backend reported as spawned, but Setup never closed. */
export class LaunchStillOpenError extends Error {
  constructor() {
    super(
      "Hermes was started, but Setup didn't close by itself. If the desktop app hasn't opened, " +
        'run `hermes desktop` from a terminal.'
    )
    this.name = 'LaunchStillOpenError'
  }
}

/**
 * Run the launch invoke so the caller ALWAYS settles: the backend's error, the
 * backstop's timeout, or (when the invoke succeeds but the process outlives
 * `LAUNCH_EXIT_GRACE_MS`) a `LaunchStillOpenError`. On a real success the
 * process exits during the grace wait and this never returns.
 */
export async function settleLaunch(request: () => Promise<unknown>): Promise<void> {
  await raceBackstop(request)
  await new Promise(resolve => setTimeout(resolve, LAUNCH_EXIT_GRACE_MS))
  throw new LaunchStillOpenError()
}

async function raceBackstop(request: () => Promise<unknown>): Promise<void> {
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
