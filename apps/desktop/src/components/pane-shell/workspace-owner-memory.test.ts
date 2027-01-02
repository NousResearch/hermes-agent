// @vitest-environment jsdom
import { beforeEach, describe, expect, it, vi } from 'vitest'

const PLATO = { workspaceMode: 'bots' as const, workspaceOwnerKey: 'bot:local::plato', workspaceTabTitle: 'Bot Chat' }

async function launch() {
  vi.resetModules()

  return import('./workspace-scope')
}

beforeEach(() => window.localStorage.clear())

describe('agent tabs after a refresh (#178649)', () => {
  it('carry the agent’s name before the roster answers, as a tab and in main', async () => {
    const before = await launch()
    before.setWorkspaceOwnerLabel('bot:local::plato', 'Plato')
    before.setWorkspaceOwnerChats('bot:local::plato', ['plato-chat'])

    const after = await launch()
    expect(after.workspaceOwnerTitle('Bot Chat', PLATO, 'plato-chat')).toBe('Plato')
    expect(after.workspaceOwnerTitle('Bot Chat', undefined, 'plato-chat')).toBe('Plato')
  })

  it('a renamed agent’s old entry gives its chat up to the new one', async () => {
    const before = await launch()
    before.setWorkspaceOwnerLabel('bot:local::plato', 'Plato')
    before.setWorkspaceOwnerChats('bot:local::plato', ['plato-chat'])

    const after = await launch()
    after.setWorkspaceOwnerLabel('bot:local::aristotle', 'Aristotle')
    after.setWorkspaceOwnerChats('bot:local::aristotle', ['plato-chat'])
    expect(after.workspaceOwnerTitle('Bot Chat', undefined, 'plato-chat')).toBe('Aristotle')
  })
})
