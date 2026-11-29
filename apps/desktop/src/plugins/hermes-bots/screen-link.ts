/**
 * A link the user clicked in a bot's chat opens in THAT bot's Screen browser
 * (`display.openUrl` on the bot's own gateway) and raises its Screen tab, so
 * the page lands in the bot's own cookie jar where the bot can see it.
 *
 * Only for a bot whose host has a Screen. Everything else answers `false` and
 * the caller keeps today's behaviour (the right-rail browser): a host whose
 * `display.status` says unsupported (Windows, macOS), a Hermes without the
 * `display.*` surface, or one without `display.openUrl` (method-not-found is
 * silent, so older and other servers keep working).
 */

import { host } from '@hermes/plugin-sdk'
import type { PluginProfileRoute } from '@hermes/plugin-sdk'

import { $botMeta, $lastRoster } from './data'
import { botRosterMeta } from './routing'
import { botForEvent } from './screen-autoraise'
import { displayRequest, type DisplayStatus, isDisplayUnavailable } from './screen-connection'
import { openBotScreen } from './screen-open'
import { $screenState, screenStateFor, setScreenStatus, setScreenUnavailable } from './screen-state'
import type { RosterRow } from './types'

export type ScreenLinkOwner = Pick<PluginProfileRoute, 'connectionId' | 'profile'> & Partial<PluginProfileRoute>

/** The roster row for the chat's owner; a synthesized remote row when the roster has not loaded it. */
export function botForLinkOwner(owner: ScreenLinkOwner, roster: RosterRow[] = $lastRoster.get()): RosterRow {
  const profile = owner.targetProfile || owner.profile
  const known = botForEvent(roster, { connectionId: owner.connectionId, profile })

  if (known) {
    return known
  }

  const route = {
    connectionId: owner.connectionId,
    mode: 'remote' as const,
    profile: owner.profile,
    targetProfile: profile
  }

  return {
    name: route.profile,
    connectionId: route.connectionId,
    connectionKind: 'remote',
    sourceScoped: true,
    route
  } as RosterRow
}

/** Does `bot`'s host have a Screen? Cached `display.status` first, else one request. */
export async function botHasScreen(bot: RosterRow): Promise<boolean> {
  const cached = screenStateFor($screenState.get(), bot)

  if (cached?.unavailable) {
    return false
  }

  if (cached?.status) {
    return Boolean(cached.status.supported)
  }

  try {
    const status = await displayRequest<DisplayStatus>(bot, 'display.status')
    setScreenStatus(bot, status)

    return Boolean(status.supported)
  } catch (error) {
    if (isDisplayUnavailable(error)) {
      setScreenUnavailable(bot)
    }

    return false
  }
}

/**
 * Open `url` in the owner's Screen browser. `true` when the Screen handled it
 * (the tab is raised only while `isCurrent()` still holds), `false` when the
 * caller should fall back to its usual browser.
 */
export async function openScreenLink(owner: ScreenLinkOwner, url: string, isCurrent: () => boolean): Promise<boolean> {
  const bot = botForLinkOwner(owner)

  if (!(await botHasScreen(bot))) {
    return false
  }

  try {
    await displayRequest(bot, 'display.openUrl', { url })
  } catch (error) {
    if (!isDisplayUnavailable(error)) {
      // A real failure (a human holds the screen, the browser would not start): say so,
      // then let the caller open the link where it always did so the click is not lost.
      host.notify({ kind: 'info', message: error instanceof Error ? error.message : String(error) })
    }

    return false
  }

  if (isCurrent()) {
    openBotScreen(bot, botRosterMeta(bot, $botMeta.get()) ?? null)
  }

  return true
}
