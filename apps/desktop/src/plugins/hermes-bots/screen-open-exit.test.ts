/**
 * The Screen opens over the window, mounted in a workspace tab: its Exit closes that tab and goes back to the
 * Overview, where the screen's picture is.
 */
import type { ReactElement } from 'react'
import { afterEach, beforeEach, expect, it, type Mock, vi } from 'vitest'

import type { RosterRow } from './types'

const workspace = vi.hoisted(() => ({
  closes: [] as Array<Mock<() => void>>,
  renders: [] as Array<() => ReactElement<{ onExit: () => void }>>
}))
const overview = vi.hoisted(() => ({ open: false, toggle: vi.fn() }))

vi.mock('@hermes/plugin-sdk', async original => ({
  ...(await original<object>()),
  host: {
    openWorkspace: (
      _id: string,
      options: { onClose?: () => void; render: () => ReactElement<{ onExit: () => void }> }
    ) => {
      const close = vi.fn(() => options.onClose?.())

      workspace.closes.push(close)
      workspace.renders.push(options.render)

      return close
    },
    state: { overviewOpen: { get: () => overview.open } },
    toggleOverviewPane: overview.toggle
  }
}))
vi.mock('./data', async () => ({
  $botMeta: (await import('nanostores')).atom({}),
  botSelectionKey: (bot: RosterRow) => bot.name
}))
vi.mock('./screen-autoraise', () => ({ noteScreenTabClosed: () => {}, noteScreenTabOpened: () => {} }))
vi.mock('./screen-pane', () => ({ BotScreenPane: () => null }))

import { openBotScreen } from './screen-open'

const bot: RosterRow = { name: 'ops' }
const exit = (index = 0) => workspace.renders[index]().props.onExit()

beforeEach(() => {
  workspace.closes.length = 0
  workspace.renders.length = 0
  overview.open = false
  overview.toggle.mockClear()
})

afterEach(() => {
  // Close whatever a test left open, so the next one starts with no Screen tab.
  for (const close of workspace.closes) {
    close()
  }
})

it('closes its tab on Exit and opens the Overview it goes back to', () => {
  openBotScreen(bot)
  exit()

  expect(workspace.closes[0]).toHaveBeenCalledOnce()
  expect(overview.toggle).toHaveBeenCalledOnce()

  // Closed, it opens afresh: no tab is left behind to refocus.
  openBotScreen(bot)
  expect(workspace.closes).toHaveLength(2)
})

it('leaves an Overview that is already open as it is', () => {
  overview.open = true
  openBotScreen(bot)
  exit()

  expect(workspace.closes[0]).toHaveBeenCalledOnce()
  expect(overview.toggle).not.toHaveBeenCalled()
})
