import { enableCompileCache } from 'node:module'
import path from 'node:path'

import { PRODUCT_IDENTITY, type ProductIdentity, resolveIdentityUserData } from './product-identity'

/** Enable Node's on-disk V8 bytecode cache for main-process modules inside the
 *  product's final userData folder (shared with applyDesktopIdentity).
 *  Node keys entries by runtime version, architecture, and source hash, so updates
 *  recompile changed chunks automatically, and honors NODE_DISABLE_COMPILE_CACHE=1. */
export function enableMainCompileCache(
  app: { getPath(name: 'appData' | 'userData'): string },
  identity: Readonly<ProductIdentity> = PRODUCT_IDENTITY,
  env: NodeJS.ProcessEnv = process.env,
  enable: ((cacheDir?: string) => unknown) | undefined = enableCompileCache
): string | null {
  if (typeof enable !== 'function') {
    return null
  }

  try {
    const baseDir = resolveIdentityUserData(app, identity, env)

    if (!baseDir || !path.isAbsolute(baseDir)) {
      return null
    }

    const cacheDir = path.join(baseDir, 'v8-compile-cache')
    enable(cacheDir)

    return cacheDir
  } catch {
    return null
  }
}
