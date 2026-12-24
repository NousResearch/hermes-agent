import { enableCompileCache } from 'node:module'
import path from 'node:path'

import { resolveDesktopUserData } from './data-paths'

/** Enable Node's on-disk V8 bytecode cache for main-process modules inside userData.
 *  Node keys entries by runtime version, architecture, and source hash, so updates
 *  recompile changed chunks automatically, and honors NODE_DISABLE_COMPILE_CACHE=1. */
export function enableMainCompileCache(
  getUserDataDir: () => string,
  env: NodeJS.ProcessEnv = process.env,
  enable: ((cacheDir?: string) => unknown) | undefined = enableCompileCache
): string | null {
  if (typeof enable !== 'function') {
    return null
  }

  try {
    const override = env.HERMES_DESKTOP_USER_DATA_DIR?.trim()
    const baseDir = override ? path.resolve(override) : ((d => (d ? resolveDesktopUserData(d, env) : ''))(getUserDataDir()))

    if (!baseDir) {
      return null
    }

    const cacheDir = path.join(baseDir, 'v8-compile-cache')
    enable(cacheDir)

    return cacheDir
  } catch {
    return null
  }
}
