import { LOCAL_CONNECTION_ID } from '@hermes/shared'
import type { ReadableAtom } from 'nanostores'

import {
  $routesVersion,
  appViewForPath,
  NEW_CHAT_ROUTE,
  routePathname,
  routeSessionId,
  routeSessionOwnerFromHash
} from '@/app/routes'
import { $diskPluginsScanPending } from '@/contrib/plugins-store'
import { browserDraftOwnerFromHash } from '@/lib/browser-session-url'
import {
  $profileSelectionRevision,
  currentProfileSelectionRevision,
  ensureGatewayProfile,
  normalizeProfileKey
} from '@/store/profile'
import { isPeerInstanceWindow, windowProfileOverride } from '@/store/windows'

function waitForWebappRoute(
  $pathname: ReadableAtom<string | undefined>,
  isCurrent: () => boolean,
  signal: AbortSignal
): Promise<void> | undefined {
  const unresolved = () => {
    if (!isCurrent() || !$diskPluginsScanPending.get()) {
      return false
    }

    let pathname = $pathname.get()
    if (pathname === undefined) {
      const hashPath = routePathname(window.location.hash.slice(1)) || NEW_CHAT_ROUTE
      pathname = hashPath.startsWith('/') || hashPath.startsWith('.') ? hashPath : `/${hashPath}`
    }

    return appViewForPath(pathname, undefined, true) === 'unresolved'
  }

  if (!unresolved()) {
    return
  }

  const { promise, resolve } = Promise.withResolvers<void>()
  const check = () => {
    if (!unresolved()) {
      resolve()
    }
  }
  const offScan = $diskPluginsScanPending.listen(check)
  const offRoutes = $routesVersion.listen(check)
  const offPathname = $pathname.listen(check)
  const offSelection = $profileSelectionRevision.listen(check)
  const watchHash = $pathname.get() === undefined
  if (watchHash) {
    window.addEventListener('hashchange', check)
  }
  signal.addEventListener('abort', check, { once: true })
  check()

  return promise.finally(() => {
    offScan()
    offRoutes()
    offPathname()
    offSelection()
    if (watchHash) {
      window.removeEventListener('hashchange', check)
    }
    signal.removeEventListener('abort', check)
  })
}

export async function openWebappTabProfile({
  desktop,
  primary,
  routePathname: $pathname,
  selectionRevision,
  shouldPublish,
  signal,
  startup
}: {
  desktop: Window['hermesDesktop']
  primary: string
  routePathname: ReadableAtom<string | undefined>
  selectionRevision: number
  shouldPublish: () => boolean
  signal: AbortSignal
  startup: boolean
}) {
  const isCurrent = (revision = selectionRevision) =>
    !signal.aborted && shouldPublish() && currentProfileSelectionRevision() === revision

  while (isCurrent()) {
    const pending = waitForWebappRoute($pathname, isCurrent, signal)
    if (pending) {
      await pending
      continue
    }

    const hash = window.location.hash
    if (browserDraftOwnerFromHash(hash)) {
      return
    }

    const outerProfile = windowProfileOverride()
    const isCurrentRoute = (revision = selectionRevision) =>
      isCurrent(revision) && window.location.hash === hash && windowProfileOverride() === outerProfile
    const chatOwner = routeSessionOwnerFromHash(hash)
    const profile =
      (chatOwner?.connectionId === LOCAL_CONNECTION_ID ? chatOwner.profile : outerProfile) ??
      (startup && !isPeerInstanceWindow() && !routeSessionId(hash.slice(1))
        ? (await desktop.profile?.getDefault?.())?.profile?.trim()
        : null)
    if (!isCurrentRoute()) {
      continue
    }

    const target = normalizeProfileKey(profile)
    if (!profile || target === primary) {
      return
    }

    const routes = await desktop.getProfileRoutes?.([profile]).catch(() => null)
    if (!isCurrentRoute()) {
      continue
    }

    if (routes && !routes.some(route => normalizeProfileKey(route.profile) === target)) {
      console.warn(
        `[gateway] this gateway has no profile "${profile}" or does not serve it; this tab stays on "${primary}"`
      )
      await desktop.profile?.remember?.(primary)

      return
    }

    try {
      const activation = ensureGatewayProfile(profile)
      const activationRevision = currentProfileSelectionRevision()
      await activation
      if (isCurrentRoute(activationRevision)) {
        await desktop.profile?.remember?.(target)
      }
    } catch (error) {
      console.warn('[gateway] could not open this tab on profile "%s"; it stays on "%s"', profile, primary, error)
    }
    return
  }
}
