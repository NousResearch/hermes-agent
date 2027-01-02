/**
 * Screen auto-raise contract: a live screen-tool call on an opted-in bot whose
 * chat is in front opens the Overview, where its screen's picture is, once; a
 * manual Close, or closing the Overview it opened, holds through the burst; no
 * opt-in, a foreign profile, another agent's chat in front, a narrow window, or
 * a non-screen tool never raises.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { RosterRow } from './types'

const opened: string[] = []
let meta: Record<string, { screenAutoOpen?: boolean }> = {}

let focused: null | { connectionId: string; profile: string } = null
let narrow = false

vi.mock('@hermes/plugin-sdk', () => ({
  host: {
    onEvent: () => () => undefined,
    state: { focusedSessionOwner: { get: () => focused }, viewport: { get: () => ({ narrow }) } }
  }
}))
vi.mock('./data', () => ({
  $botMeta: { get: () => meta },
  $lastRoster: { get: () => roster },
  botSelectionKey: (bot: RosterRow) => bot.name
}))
vi.mock('./routing', () => ({
  botRosterMeta: (bot: RosterRow) => meta[bot.name],
  resolveBotConnectionRoute: (bot: RosterRow) => ({
    status: 'resolved',
    route: { connectionId: 'local', mode: 'local', profile: bot.name, targetProfile: bot.name }
  })
}))
// Raising opens the Overview, where the screen's picture is.
vi.mock('./screen-open', () => ({
  revealOverview: () => opened.push('overview') > 0,
  screenPaneId: (bot: RosterRow) => `screen:${bot.name}`
}))

const roster = [
  { name: 'parker', sourceScoped: true },
  { name: 'alfred', sourceScoped: true }
] as RosterRow[]

const toolStart = (profile: string, name: string, connectionId?: string) =>
  ({ type: 'tool.start', profile, connectionId, session_id: 's1', payload: { tool_id: 't', name } }) as never

describe('screen auto-raise', () => {
  beforeEach(async () => {
    opened.length = 0
    focused = { connectionId: 'local', profile: 'parker' }
    narrow = false
    meta = { parker: { screenAutoOpen: true }, alfred: {} }
    const mod = await import('./screen-autoraise')
    mod.resetScreenAutoRaise()
  })

  afterEach(() => {
    vi.resetModules()
  })

  it('raises once per burst for an opted-in bot, and a Close holds until the burst is over', async () => {
    const { AUTO_RAISE_COOLDOWN_MS, handleScreenToolStart, noteScreenTabClosed, noteScreenTabOpened } =
      await import('./screen-autoraise')

    const t0 = 1_000_000

    expect(handleScreenToolStart(toolStart('parker', 'computer_use'), t0)).toBe(true)
    noteScreenTabOpened(roster[0])
    // The tab is open: further calls in the run never re-front it.
    expect(handleScreenToolStart(toolStart('parker', 'browser_navigate'), t0 + 1_000)).toBe(false)

    // The user closes it mid-run: the very next click of the same run must not reopen it.
    noteScreenTabClosed(roster[0], t0 + 2_000)
    expect(handleScreenToolStart(toolStart('parker', 'computer_use'), t0 + 3_000)).toBe(false)
    expect(handleScreenToolStart(toolStart('parker', 'computer_use'), t0 + AUTO_RAISE_COOLDOWN_MS)).toBe(false)

    // A fresh run after a quiet gap may raise again.
    expect(handleScreenToolStart(toolStart('parker', 'computer_use'), t0 + 2_000 + AUTO_RAISE_COOLDOWN_MS)).toBe(true)
    expect(opened).toEqual(['overview', 'overview'])
  })

  it('never raises without the opt-in, for a non-screen tool, or for a profile no bot owns', async () => {
    const { handleScreenToolStart } = await import('./screen-autoraise')

    expect(handleScreenToolStart(toolStart('alfred', 'computer_use'), 5)).toBe(false)
    expect(handleScreenToolStart(toolStart('parker', 'terminal'), 5)).toBe(false)
    expect(handleScreenToolStart(toolStart('nobody', 'computer_use'), 5)).toBe(false)
    // Same profile name on a different source is a different bot.
    expect(handleScreenToolStart(toolStart('parker', 'computer_use', 'ssh-box'), 5)).toBe(false)
    expect(opened).toEqual([])
  })

  it('opens nothing while another agent’s chat is in front: its Overview would show that agent', async () => {
    const { handleScreenToolStart } = await import('./screen-autoraise')

    focused = { connectionId: 'local', profile: 'alfred' }
    expect(handleScreenToolStart(toolStart('parker', 'computer_use'), 5)).toBe(false)

    focused = null
    expect(handleScreenToolStart(toolStart('parker', 'computer_use'), 5)).toBe(false)
    expect(opened).toEqual([])
  })

  it('holds like a Close when the Overview it opened is closed mid-run', async () => {
    const { AUTO_RAISE_COOLDOWN_MS, handleScreenToolStart, noteOverviewClosed } = await import('./screen-autoraise')
    const t0 = 1_000_000

    expect(handleScreenToolStart(toolStart('parker', 'computer_use'), t0)).toBe(true)
    noteOverviewClosed(t0 + 2_000)
    expect(handleScreenToolStart(toolStart('parker', 'computer_use'), t0 + AUTO_RAISE_COOLDOWN_MS)).toBe(false)
    expect(handleScreenToolStart(toolStart('parker', 'computer_use'), t0 + 2_000 + AUTO_RAISE_COOLDOWN_MS)).toBe(true)
  })

  it('opens nothing on a narrow window, where the Overview would be a sheet over the chat', async () => {
    const { handleScreenToolStart } = await import('./screen-autoraise')

    narrow = true
    expect(handleScreenToolStart(toolStart('parker', 'computer_use'), 5)).toBe(false)
    expect(opened).toEqual([])
  })
})
