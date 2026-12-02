import { beforeEach, describe, expect, it, vi } from 'vitest'

vi.mock('@/hermes', () => ({
  getHermesConfigRecord: vi.fn(async () => ({})),
  saveHermesConfig: vi.fn(async () => undefined)
}))

const OWNERS_KEY = 'hermes.desktop.autoSpeakReplies.owners.v1'
const DEFAULT_KEY = 'hermes.desktop.autoSpeakReplies'

async function load() {
  vi.resetModules()
  const readAloud = await import('./read-aloud')
  const prefs = await import('./voice-prefs')
  const client = await import('@/api/client')

  return { client, prefs, readAloud }
}

beforeEach(() => {
  window.localStorage.clear()
})

describe('per-agent read-aloud', () => {
  it('turning one agent off leaves another agent speaking, and the reverse', async () => {
    window.localStorage.setItem(DEFAULT_KEY, 'true')
    const { readAloud } = await load()
    const main = { connectionId: 'local', profile: 'default' }
    const writer = { connectionId: 'local', profile: 'writer' }

    readAloud.setReadAloudFor(main, false)
    expect(readAloud.readAloudEnabledFor(main)).toBe(false)
    expect(readAloud.readAloudEnabledFor(writer)).toBe(true)

    readAloud.setReadAloudFor(writer, false)
    readAloud.setReadAloudFor(main, true)
    expect(readAloud.readAloudEnabledFor(main)).toBe(true)
    expect(readAloud.readAloudEnabledFor(writer)).toBe(false)
  })

  it("a remote gateway's `default` is a different agent from this machine's `default`", async () => {
    const { readAloud } = await load()
    const local = { connectionId: 'local', profile: 'default' }
    const remote = { connectionId: 'remote-gateway', profile: 'default' }

    readAloud.setReadAloudFor(remote, true)
    expect(readAloud.readAloudEnabledFor(remote)).toBe(true)
    expect(readAloud.readAloudEnabledFor(local)).toBe(false)
  })

  it('an agent never set follows the machine-wide value, so existing installs are unchanged', async () => {
    window.localStorage.setItem(DEFAULT_KEY, 'true')
    const { prefs, readAloud } = await load()

    expect(readAloud.readAloudEnabledFor({ connectionId: 'local', profile: 'anyone' })).toBe(true)
    await prefs.setAutoSpeakReplies(false)
    expect(readAloud.readAloudEnabledFor({ connectionId: 'local', profile: 'anyone' })).toBe(false)
  })

  it("an unpinned owner is the window's active agent (the request authority)", async () => {
    const { client, readAloud } = await load()

    client.setApiRequestProfile('analyst')
    readAloud.setReadAloudFor(undefined, true)
    expect(readAloud.readAloudEnabledFor({ connectionId: 'local', profile: 'analyst' })).toBe(true)
    expect(readAloud.readAloudEnabledFor({ connectionId: 'local', profile: 'default' })).toBe(false)

    client.setApiRequestProfile('default')
    expect(readAloud.readAloudEnabledFor()).toBe(false)
  })

  it('a rename carries the switch; a delete drops it only on its own connection', async () => {
    const { readAloud } = await load()

    readAloud.setReadAloudFor({ connectionId: 'local', profile: 'old' }, true)
    readAloud.setReadAloudFor({ connectionId: 'remote-gateway', profile: 'old' }, true)
    readAloud.migrateReadAloudForProfile('old', 'new')
    expect(readAloud.readAloudEnabledFor({ connectionId: 'local', profile: 'new' })).toBe(true)
    expect(readAloud.readAloudEnabledFor({ connectionId: 'local', profile: 'old' })).toBe(false)

    readAloud.dropReadAloudForProfile('new', '')
    expect(readAloud.readAloudEnabledFor({ connectionId: 'local', profile: 'new' })).toBe(false)
    // A remote profile that happens to share the name is another agent: untouched.
    expect(readAloud.readAloudEnabledFor({ connectionId: 'remote-gateway', profile: 'old' })).toBe(true)
  })

  it("follows another window's change to an agent's switch", async () => {
    const { readAloud } = await load()
    const owner = { connectionId: 'local', profile: 'default' }
    const next = JSON.stringify({ [readAloud.readAloudOwnerKey(owner)]: 'true' })

    window.localStorage.setItem(OWNERS_KEY, next)
    window.dispatchEvent(new StorageEvent('storage', { key: OWNERS_KEY, newValue: next }))
    expect(readAloud.readAloudEnabledFor(owner)).toBe(true)
  })
})
