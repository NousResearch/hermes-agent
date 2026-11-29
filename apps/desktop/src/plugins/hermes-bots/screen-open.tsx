/**
 * Open a bot's Screen as a main-window workspace tab (host.openWorkspace),
 * one tab per bot; a second open refocuses the existing tab.
 */

import { host } from '@hermes/plugin-sdk'

import { botSelectionKey } from './data'
import { botsText } from './i18n'
import { displayName } from './labels'
import { noteScreenTabClosed, noteScreenTabOpened } from './screen-autoraise'
import { BotScreenPane } from './screen-pane'
import { ID } from './shared'
import type { BotMeta, RosterRow } from './types'

const openTabs = new Map<string, () => void>()
/** Pane id of each open Screen tab, by bot key. */
const openTabPanes = new Map<string, string>()

export function screenPaneId(bot: RosterRow): string {
  return `plugin-workspace:${ID}:screen:${botSelectionKey(bot)}`
}

export interface OpenBotScreenOptions {
  /** Open a NEW tab beside the chat (stacked with any other open Screen) instead of over it. */
  beside?: boolean
}

/** Where a new Screen tab docks when it should sit beside the chat: with another open Screen
 *  if there is one, so following several bots stacks tabs instead of splitting again. */
function besideDock(): { pane: string; pos: 'center' | 'right' } {
  const other = openTabPanes.values().next().value

  return other ? { pane: other, pos: 'center' } : { pane: 'workspace', pos: 'right' }
}

export function openBotScreen(bot: RosterRow, meta?: BotMeta | null, options: OpenBotScreenOptions = {}): void {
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
    ...(options.beside ? { dock: besideDock() } : {}),
    title: `${displayName(bot, meta ?? null)} · ${botsText().screen.title}`,
    minWidth: '28rem',
    render: () => <BotScreenPane bot={bot} />,
    onClose: () => {
      openTabs.delete(key)
      openTabPanes.delete(key)
      noteScreenTabClosed(bot)
    }
  })

  openTabs.set(key, close)
  openTabPanes.set(key, screenPaneId(bot))
  noteScreenTabOpened(bot)
}
