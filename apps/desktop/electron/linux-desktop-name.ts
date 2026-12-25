/**
 * On Linux Electron names this process to the desktop through the `CHROME_DESKTOP`
 * environment variable, and keeps needing it there (Wayland app id, notifications,
 * the `hermes://` registration). Chromium-based browsers read the same variable as
 * THEIR name. One that inherits ours takes itself for Hermes: it asks whether it
 * already handles `hermes://`, hears yes, and drops the link instead of handing it
 * to the app. So no browser, shell or gateway that Hermes starts may inherit it.
 */
const DESKTOP_NAME_KEY = 'CHROME_DESKTOP'

/** Drop Hermes's desktop name from an environment built for a child process. */
export function dropOwnDesktopName(env: NodeJS.ProcessEnv): void {
  delete env[DESKTOP_NAME_KEY]
}

/**
 * Start a child that inherits this process's own environment (`shell.openExternal`,
 * `shell.openPath`, a bare `spawn`) without the name. Both start it before they return, so the name is
 * back before anything else in this process reads it.
 */
export function withoutOwnDesktopName<T>(start: () => T, env: NodeJS.ProcessEnv = process.env): T {
  const name = env[DESKTOP_NAME_KEY]

  // Also a start nested in another one (Electron can run it while the first waits for
  // a Wayland activation token): the outer call restores the name.
  if (name === undefined) {
    return start()
  }

  delete env[DESKTOP_NAME_KEY]

  try {
    return start()
  } finally {
    env[DESKTOP_NAME_KEY] = name
  }
}
