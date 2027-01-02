/**
 * Open a bot's Screen over the whole window, mounted in a workspace tab (host.openWorkspace),
 * one per bot; a second open refocuses the existing one.
 */

import { Codicon, host } from '@hermes/plugin-sdk'

import { ensureBotMetadata } from './canonical-chat'
import { $botMeta, botSelectionKey, saveBotMeta } from './data'
import { botsText } from './i18n'
import { displayName } from './labels'
import { botRosterMeta } from './routing'
import { noteScreenTabClosed, noteScreenTabOpened } from './screen-autoraise'
import { displayRequest, type DisplayStatus } from './screen-connection'
import { BotScreenPane } from './screen-pane'
import { setScreenStatus } from './screen-state'
import { ID } from './shared'
import type { BotMeta, RosterRow } from './types'

const openTabs = new Map<string, () => void>()

export function screenPaneId(bot: RosterRow): string {
  return `plugin-workspace:${ID}:screen:${botSelectionKey(bot)}`
}

/** Open the Overview, where a bot's screen shows as a picture, unless it is open already; whether this opened it.
 *  Older shells have no Overview to open. */
export function revealOverview(): boolean {
  const open = host.state && 'overviewOpen' in host.state && host.state.overviewOpen?.get()

  return !open && typeof host.toggleOverviewPane === 'function' && host.toggleOverviewPane()
}

/** The Screen covers the window while it is open (its tab is only where it mounts): leaving it closes the tab and
 *  goes back to the Overview, where the screen's picture is, not to whichever tab sat beside it. */
function exitBotScreen(key: string): void {
  openTabs.get(key)?.()
  revealOverview()
}

export function openBotScreen(bot: RosterRow, meta?: BotMeta | null): void {
  if (typeof host.openWorkspace !== 'function') {
    host.notify({ kind: 'info', message: botsText().screen.openNeedsUpdate })

    return
  }

  const key = botSelectionKey(bot)

  if (openTabs.has(key)) {
    host.revealPane(screenPaneId(bot))

    return
  }

  const close = host.openWorkspace(`${ID}:screen:${key}`, {
    title: `${displayName(bot, meta ?? botRosterMeta(bot, $botMeta.get()))} · ${botsText().screen.title}`,
    // On a phone the chat beside it keeps its 80px floor: a wider pane would put Take over off the screen.
    minWidth: 'min(22rem, 100vw - 80px)',
    surface: 'tool-panel',
    tabLead: () => <Codicon name="hubot" size="0.8125rem" />,
    render: () => <BotScreenPane bot={bot} onExit={() => exitBotScreen(key)} />,
    onClose: () => {
      openTabs.delete(key)
      noteScreenTabClosed(bot)
    }
  })

  openTabs.set(key, close)
  noteScreenTabOpened(bot)
}

/** Flip "open Screen when the bot uses it" for one bot, from what is stored for it, and say which
 *  way it went. */
export async function toggleBotScreenAutoOpen(bot: RosterRow): Promise<void> {
  const b = botsText()

  try {
    const current = await ensureBotMetadata(bot)
    const next = !current.screenAutoOpen

    void saveBotMeta(bot, { screenAutoOpen: next })
    host.notify({
      kind: 'info',
      message: (next ? b.screen.autoOpenOnToast : b.screen.autoOpenOffToast)(displayName(bot, current))
    })
  } catch (error) {
    host.notifyError?.(error, b.bot.metadataLoadFailed)
  }
}

/** Start a bot's screen: the request its pane makes, with the status the backend answers taken as
 *  what every surface shows. A screen that will not start rejects with the backend's reason. */
export async function startBotScreen(bot: RosterRow): Promise<void> {
  setScreenStatus(bot, await displayRequest<DisplayStatus>(bot, 'display.start'))
}
