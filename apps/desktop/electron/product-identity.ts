// product-identity.ts — the typed build-time product identity.
//
// product-identity.cjs is the single derivation of every name-shaped
// value a variant owns (product name, appId, channel). Dev bundles and
// test runs import the .cjs itself so the derivation exists in exactly
// one place.

import { mkdirSync } from 'node:fs'
// without this rename it breaks due to some bundler injection of the same name
import { createRequire as nodeCreateRequire } from 'node:module'
import path from 'node:path'

import type devIdentity from '../product-identity.cjs'

import { resolveDesktopUserData } from './data-paths'

/** Mirrors product-identity.cjs (see product-identity.d.cts). */
export type ProductIdentity = typeof devIdentity

declare const __HERMES_PRODUCT_IDENTITY__: ProductIdentity

/** The baked identity of this artifact (dev bundles derive it live). */
export const PRODUCT_IDENTITY: Readonly<ProductIdentity> =
  typeof __HERMES_PRODUCT_IDENTITY__ === 'undefined'
    ? Object.freeze(nodeCreateRequire(import.meta.url)('../product-identity.cjs') as ProductIdentity)
    : Object.freeze(__HERMES_PRODUCT_IDENTITY__)

interface IdentityPaths {
  getPath(name: 'appData' | 'userData'): string
}

const isSeparate = (identity: Readonly<ProductIdentity>): boolean =>
  identity.light || Boolean(identity.token) || identity.appNamePascal !== identity.artifactNamePascal

/** The userData folder this build runs on. Call it before `applyDesktopIdentity`, which moves `userData` there. */
export function desktopUserDataPath(
  app: IdentityPaths,
  identity: Readonly<ProductIdentity> = PRODUCT_IDENTITY,
  env: NodeJS.ProcessEnv = {}
): string {
  // An isolated Windows launch can supply userData without a resolvable appData folder.
  const base: string =
    env.HERMES_DESKTOP_USER_DATA_DIR ||
    (isSeparate(identity) ? path.join(app.getPath('appData'), identity.appNamePascal) : app.getPath('userData'))

  return resolveDesktopUserData(base, env)
}

/** Pin before the first userData lookup and single-instance lock. Electron's
 * later display-name changes must not redirect an installed build's state.
 * Stable full Desktop and Store share the historical directory. Light
 * must be able to run alongside them even when it has no channel suffix.
 */
export function applyDesktopIdentity(
  app: IdentityPaths & {
    setPath(name: 'userData', value: string): void
    setName(name: string): void
  },
  identity: Readonly<ProductIdentity> = PRODUCT_IDENTITY,
  env: NodeJS.ProcessEnv = {}
): string | null {
  const separate: boolean = isSeparate(identity)
  if (separate || env.HERMES_DESKTOP_USER_DATA_DIR || env.HERMES_DATA_DIR_SUFFIX) {
    const userData: string = desktopUserDataPath(app, identity, env)
    mkdirSync(userData, { recursive: true })
    app.setPath('userData', userData)
  }

  if (!separate) {
    return null
  }
  app.setName(identity.displayName)

  return identity.displayName
}
