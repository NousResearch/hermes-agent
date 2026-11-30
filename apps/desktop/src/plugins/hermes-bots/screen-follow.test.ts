/**
 * "Show Screen when selected": selecting an opted-in bot's chat opens its
 * Screen beside the chat; startup restore, re-emissions of the same selection,
 * bots without the opt-in or without a Screen never open anything, and a
 * closed Screen stays closed until the user selects the bot again.
 */
import { beforeEach, describe, expect, it, vi } from 'vitest'

import type { RosterRow } from './types'

const opened: { name: string; beside?: boolean }[] = []
let meta: Record<string, { screenFollowSelection?: boolean }> = {}
let hasScreen = true

const roster = [
  { name: 'parker', connectionId: 'r730', sourceScoped: true },
  { name: 'alfred', connectionId: 'r730', sourceScoped: true }
] as RosterRow[]

vi.mock('@hermes/plugin-sdk', () => ({ host: { state: {} } }))
vi.mock('./data', () => ({ $botMeta: { get: () => meta }, $lastRoster: { get: () => roster } }))
vi.mock('./routing', () => ({ botRosterMeta: (bot: RosterRow) => meta[bot.name] }))
vi.mock('./screen-autoraise', () => ({
  botForEvent: (rows: RosterRow[], event: { connectionId?: string; profile?: string }) =>
    rows.find(row => row.connectionId === event.connectionId && row.name === event.profile) ?? null
}))
vi.mock('./screen-link', () => ({ botHasScreen: () => Promise.resolve(hasScreen) }))
vi.mock('./screen-open', () => ({
  openBotScreen: (bot: RosterRow, _meta: unknown, options?: { beside?: boolean }) => {
    opened.push({ name: bot.name, beside: options?.beside })
  }
}))

const parker = { connectionId: 'r730', profile: 'parker' }
const alfred = { connectionId: 'r730', profile: 'alfred' }

describe('screen follows the selected bot', () => {
  beforeEach(async () => {
    opened.length = 0
    meta = { parker: { screenFollowSelection: true }, alfred: {} }
    hasScreen = true
    const mod = await import('./screen-follow')
    mod.resetScreenFollowSelection()
  })

  it('opens an opted-in bot’s Screen beside its chat when the user selects it, never at startup', async () => {
    const { handleSelectionChange } = await import('./screen-follow')

    // Restored selection at startup.
    expect(await handleSelectionChange('parker-chat', parker)).toBe(false)
    expect(await handleSelectionChange('alfred-chat', alfred)).toBe(false)
    expect(await handleSelectionChange('parker-chat', parker)).toBe(true)

    expect(opened).toEqual([{ name: 'parker', beside: true }])
  })

  it('does not re-front a Screen the user closed until they reselect the bot', async () => {
    const { handleSelectionChange } = await import('./screen-follow')

    await handleSelectionChange(null, null)
    expect(await handleSelectionChange('parker-chat', parker)).toBe(true)
    // The user closes the tab; the same selection re-emits (session list refresh, owner re-resolve).
    expect(await handleSelectionChange('parker-chat', parker)).toBe(false)
    expect(await handleSelectionChange('parker-chat', { ...parker, connectionId: 'r730' })).toBe(false)
    // Away and back again is a fresh selection.
    expect(await handleSelectionChange('alfred-chat', alfred)).toBe(false)
    expect(await handleSelectionChange('parker-chat-2', parker)).toBe(true)

    expect(opened.map(open => open.name)).toEqual(['parker', 'parker'])
  })

  it('waits for a selected chat’s owner to resolve, but not for one restored at startup', async () => {
    const { handleSelectionChange } = await import('./screen-follow')

    await handleSelectionChange('startup-chat', null)
    // Startup chat's owner resolves later: not a selection.
    expect(await handleSelectionChange('startup-chat', parker)).toBe(false)

    expect(await handleSelectionChange('picked-chat', null)).toBe(false)
    expect(await handleSelectionChange('picked-chat', parker)).toBe(true)

    expect(opened.map(open => open.name)).toEqual(['parker'])
  })

  it('never opens without the opt-in or on a host without a Screen', async () => {
    const { handleSelectionChange } = await import('./screen-follow')

    await handleSelectionChange(null, null)
    expect(await handleSelectionChange('alfred-chat', alfred)).toBe(false)

    hasScreen = false
    expect(await handleSelectionChange('parker-chat', parker)).toBe(false)
    // Same profile name on another source is another bot.
    hasScreen = true
    expect(await handleSelectionChange('other-chat', { connectionId: 'omen', profile: 'parker' })).toBe(false)

    expect(opened).toEqual([])
  })

  it('drops an open the user moved past while the host was being asked', async () => {
    const { handleSelectionChange } = await import('./screen-follow')

    await handleSelectionChange(null, null)
    const first = handleSelectionChange('parker-chat', parker)
    await handleSelectionChange('alfred-chat', alfred)

    expect(await first).toBe(false)
    expect(opened).toEqual([])
  })
})
