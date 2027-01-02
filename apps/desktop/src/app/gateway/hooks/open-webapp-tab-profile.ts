import { LOCAL_CONNECTION_ID } from '@hermes/shared'

import { routeSessionId, routeSessionOwnerFromHash } from '@/app/routes'
import { browserDraftOwnerFromHash } from '@/lib/browser-session-url'
import { ensureGatewayProfile, normalizeProfileKey } from '@/store/profile'
import { isPeerInstanceWindow, windowProfileOverride } from '@/store/windows'

/**
 * Open a Webapp tab on the profile it was loaded for, the way a live switch reaches it. The tab's one
 * socket answers for the profile its gateway runs as (`primary`) when a request names none, as its REST
 * does; any other profile rides that socket with `profile` on every request. So the profile the restored
 * chat's own route names (opening it drops the tab's `?profile=`), else the tab's `?profile=` (which a live
 * switch keeps current, so a reload lands where the user was), else on a cold boot the origin's saved
 * default, is selected on top of the primary instead of becoming it.
 */
export async function openWebappTabProfile(desktop: Window['hermesDesktop'], primary: string, startup: boolean) {
  const chatOwner = routeSessionOwnerFromHash()

  const profile = browserDraftOwnerFromHash()
    ? null
    : ((chatOwner?.connectionId === LOCAL_CONNECTION_ID ? chatOwner.profile : windowProfileOverride()) ??
      (startup && !isPeerInstanceWindow() && !routeSessionId(window.location.hash.replace(/^#/, ''))
        ? (await desktop.profile?.getDefault?.())?.profile?.trim()
        : null))

  if (!profile || normalizeProfileKey(profile) === primary) {
    return
  }

  // A stale link or bookmark can name a profile this gateway no longer has or does not serve: stay on its own.
  const routes = await desktop.getProfileRoutes?.([profile]).catch(() => null)

  if (routes && !routes.some(route => normalizeProfileKey(route.profile) === normalizeProfileKey(profile))) {
    console.warn(
      `[gateway] this gateway has no profile "${profile}" or does not serve it; this tab stays on "${primary}"`
    )
    await desktop.profile?.remember?.(primary)

    return
  }

  try {
    await ensureGatewayProfile(profile)
    // As a live switch does: the address names the profile the tab is on, so a reload lands here and
    // files and the terminal, which fall back to the address's profile, follow it.
    await desktop.profile?.remember?.(normalizeProfileKey(profile))
  } catch (error) {
    console.warn('[gateway] could not open this tab on profile "%s"; it stays on "%s"', profile, primary, error)
  }
}
