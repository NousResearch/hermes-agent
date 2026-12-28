import fs from 'node:fs'
import path from 'node:path'

import { directoryExists } from './fs-probes'

// Windows: is `commandPath` this Desktop app's own executable (or another packaged
// Electron app), rather than a Hermes CLI? Moved out of main.ts unchanged.
const IS_WINDOWS = process.platform === 'win32'

function normalizeExecutablePathForCompare(commandPath: unknown): string | null {
  if (!commandPath) {
    return null
  }

  let resolved = path.resolve(String(commandPath))

  try {
    resolved = fs.realpathSync.native ? fs.realpathSync.native(resolved) : fs.realpathSync(resolved)
  } catch {
    // Fallback to path.resolve() above.
  }

  return IS_WINDOWS ? resolved.toLowerCase() : resolved
}

export function looksLikeDesktopAppBinary(commandPath: unknown): boolean {
  if (!IS_WINDOWS || !commandPath) {
    return false
  }

  const normalizedCandidate = normalizeExecutablePathForCompare(commandPath)
  const normalizedCurrentExec = normalizeExecutablePathForCompare(process.execPath)

  if (normalizedCandidate && normalizedCurrentExec && normalizedCandidate === normalizedCurrentExec) {
    return true
  }

  let resolved = path.resolve(String(commandPath))

  try {
    resolved = fs.realpathSync.native ? fs.realpathSync.native(resolved) : fs.realpathSync(resolved)
  } catch {
    // Keep resolved path fallback.
  }

  const resourcesDir = path.join(path.dirname(resolved), 'resources')

  // existsSync for the archive: Electron's asar shim stats app.asar itself as a directory (so
  // fileExists was always false) and constructs the deprecated fs.Stats doing it (#96857).
  return (
    fs.existsSync(path.join(resourcesDir, 'app.asar')) || directoryExists(path.join(resourcesDir, 'app.asar.unpacked'))
  )
}
