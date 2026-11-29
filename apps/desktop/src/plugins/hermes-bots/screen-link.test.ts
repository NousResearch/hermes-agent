/**
 * A chat link opens in the owning bot's Screen browser only when that bot's
 * host has a Screen; method-not-found and unsupported hosts answer `false`
 * silently so the caller keeps its usual browser.
 */
import { beforeEach, describe, expect, it, vi } from 'vitest'

import type { RosterRow } from './types'

const notify = vi.fn()
const displayRequest = vi.fn()
const openBotScreen = vi.fn()
let roster: RosterRow[] = []

vi.mock('@hermes/plugin-sdk', () => ({ host: { notify: (...args: unknown[]) => notify(...args) } }))
vi.mock('./data', () => ({
  $botMeta: { get: () => ({}) },
  $lastRoster: { get: () => roster },
  botSelectionKey: (bot: RosterRow) => `${bot.connectionId ?? ''}::${bot.name}`
}))
vi.mock('./routing', () => ({ botRosterMeta: () => null }))
vi.mock('./screen-autoraise', () => ({
  botForEvent: (rows: RosterRow[], event: { connectionId?: string; profile?: string }) =>
    rows.find(row => row.connectionId === event.connectionId && row.name === event.profile) ?? null
}))
vi.mock('./screen-open', () => ({ openBotScreen: (...args: unknown[]) => openBotScreen(...args) }))
vi.mock('./screen-connection', () => ({
  displayRequest: (...args: unknown[]) => displayRequest(...args),
  isDisplayUnavailable: (error: { code?: number }) => error?.code === -32601
}))

const owner = { connectionId: 'r730', profile: 'agtech', mode: 'remote' as const }
const methodNotFound = Object.assign(new Error('Method not found'), { code: -32601 })

function answer(status: unknown, openUrl: unknown = { url: 'u', target_id: 't', reused: false }) {
  displayRequest.mockImplementation((_bot: RosterRow, method: string) => {
    const value = method === 'display.status' ? status : openUrl

    return value instanceof Error ? Promise.reject(value) : Promise.resolve(value)
  })
}

describe('openScreenLink', () => {
  beforeEach(async () => {
    vi.resetModules()
    notify.mockReset()
    displayRequest.mockReset()
    openBotScreen.mockReset()
    roster = []
  })

  it('opens the URL on the bot’s own gateway and raises its Screen', async () => {
    roster = [{ name: 'agtech', connectionId: 'r730', sourceScoped: true } as RosterRow]
    answer({ supported: true })
    const { openScreenLink } = await import('./screen-link')

    await expect(openScreenLink(owner, 'https://example.com/', () => true)).resolves.toBe(true)

    expect(displayRequest).toHaveBeenCalledWith(roster[0], 'display.openUrl', { url: 'https://example.com/' })
    expect(openBotScreen).toHaveBeenCalledWith(roster[0], null)
  })

  it('uses a synthesized remote row when the roster has not loaded the bot', async () => {
    answer({ supported: true })
    const { openScreenLink } = await import('./screen-link')

    await openScreenLink(owner, 'https://example.com/', () => true)

    expect(displayRequest).toHaveBeenLastCalledWith(
      expect.objectContaining({ name: 'agtech', connectionId: 'r730', route: expect.objectContaining(owner) }),
      'display.openUrl',
      { url: 'https://example.com/' }
    )
  })

  it('does nothing on a host whose Screen is unsupported', async () => {
    answer({ supported: false })
    const { openScreenLink } = await import('./screen-link')

    await expect(openScreenLink(owner, 'https://example.com/', () => true)).resolves.toBe(false)

    expect(displayRequest).not.toHaveBeenCalledWith(expect.anything(), 'display.openUrl', expect.anything())
    expect(openBotScreen).not.toHaveBeenCalled()
  })

  it('degrades silently when the server has no display.* or no display.openUrl', async () => {
    answer(methodNotFound)
    let mod = await import('./screen-link')
    await expect(mod.openScreenLink(owner, 'https://example.com/', () => true)).resolves.toBe(false)

    vi.resetModules()
    answer({ supported: true }, methodNotFound)
    mod = await import('./screen-link')
    await expect(mod.openScreenLink(owner, 'https://example.com/', () => true)).resolves.toBe(false)

    expect(notify).not.toHaveBeenCalled()
    expect(openBotScreen).not.toHaveBeenCalled()
  })

  it('says why a real failure happened and lets the caller fall back', async () => {
    answer({ supported: true }, new Error('A human has taken over this desktop'))
    const { openScreenLink } = await import('./screen-link')

    await expect(openScreenLink(owner, 'https://example.com/', () => true)).resolves.toBe(false)

    expect(notify).toHaveBeenCalledWith(expect.objectContaining({ message: 'A human has taken over this desktop' }))
    expect(openBotScreen).not.toHaveBeenCalled()
  })

  it('opens the page but does not raise the Screen once the user has left the chat', async () => {
    answer({ supported: true })
    const { openScreenLink } = await import('./screen-link')

    await expect(openScreenLink(owner, 'https://example.com/', () => false)).resolves.toBe(true)

    expect(openBotScreen).not.toHaveBeenCalled()
  })

  it('reuses a cached display.status instead of asking again', async () => {
    answer({ supported: true })
    const { openScreenLink } = await import('./screen-link')

    await openScreenLink(owner, 'https://example.com/a', () => true)
    await openScreenLink(owner, 'https://example.com/b', () => true)

    expect(displayRequest.mock.calls.filter(call => call[1] === 'display.status')).toHaveLength(1)
  })
})
