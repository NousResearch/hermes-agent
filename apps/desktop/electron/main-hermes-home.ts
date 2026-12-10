// The Hermes home the desktop main process runs against, resolved once at boot.
// Resolving it here also registers it with the file-preview read guard, so the
// home's (and every profile's) credential stores are refused before any IPC
// read can be served.

import { resolveDesktopHermesHome } from './data-paths'
import { directoryExists } from './fs-probes'
import { setSensitiveHermesHome } from './hardening'
import { readWindowsUserEnvVar } from './windows-user-env'

export function resolveMainHermesHome(home: string): string {
  const hermesHome = resolveDesktopHermesHome({
    home,
    directoryExists,
    readWindowsHome: (): string | null => readWindowsUserEnvVar('HERMES_HOME')
  })

  setSensitiveHermesHome(hermesHome)

  // The resolved home must reach every child, not just this module. A GUI
  // launch (Explorer, a shortcut) inherits Explorer's environment snapshot,
  // which predates a HERMES_HOME set later in the user environment; the
  // registry read above resolves the right home, but a child spawned with
  // `{ ...process.env }` — notably the backend-resolution probes — would not
  // see it. The store launcher then pins the platform default root
  // (%LOCALAPPDATA%\hermes on Windows), finds no committed dependency
  // environment there and exits 1, which the backend resolver reads as "no
  // usable install" and answers with the first-run setup card instead of
  // starting the healthy local install. An explicit HERMES_HOME already in the
  // environment wins: never overwrite the launcher's own choice.
  if (!process.env.HERMES_HOME) {
    process.env.HERMES_HOME = hermesHome
  }

  return hermesHome
}
