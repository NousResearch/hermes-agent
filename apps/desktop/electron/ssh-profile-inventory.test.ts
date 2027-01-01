import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { afterEach, expect, it, vi } from 'vitest'

import { evictConnectionCaches, sshRosterCache } from './connection-caches'
import { createMachineNotes } from './machine-notes'
import { createSshProfileInventory, profileNamesFromApi } from './ssh-profile-inventory'

const root = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-ssh-inventory-'))
const box = { agentExec: true, host: 'box.lan', id: 'box', kind: 'ssh' as const, label: 'Box', user: 'me' }

afterEach(() => {
  vi.useRealTimers()
  evictConnectionCaches('box')
  fs.rmSync(path.join(root, 'gateway-connection-notes.json'), { force: true })
})

/** A host answering the inventory's own commands; `presence` is what it says of Hermes. */
function rig(presence: () => string, connectedProfiles: () => null | Promise<unknown> = () => null) {
  const openSession = vi.fn(() => ({
    close: async () => undefined,
    exec: async (command: string) => {
      if (command.includes('uname -s')) {
        return 'Linux\nx86_64\n'
      }

      if (command.includes('HERMES_ABSENT')) {
        return presence()
      }

      return command.includes('/profiles') ? 'coder\n' : command.includes('install_id') ? '' : '/home/me/.hermes\n'
    },
    open: async () => undefined
  }))
  const notes = createMachineNotes(root)
  const announceConnection = vi.fn()
  const announceRoster = vi.fn()

  return {
    announceConnection,
    announceRoster,
    inventory: createSshProfileInventory({
      announceConnection,
      announceRoster,
      connectedProfiles,
      log: () => undefined,
      notes,
      openSession
    }),
    notes,
    openSession
  }
}

it('an ssh machine with no Hermes is no agent machine until Hermes is found on it', async () => {
  vi.useFakeTimers()
  let answer = 'HERMES_ABSENT\n'
  const { announceConnection, inventory, notes, openSession } = rig(() => answer)

  expect(await inventory.read(box)).toBeNull()
  expect(notes.of(box)).toEqual({ agentToolsOnly: true })
  expect(announceConnection).toHaveBeenCalledWith('box')

  // Not asked again on every roster read, and the finding never covers another address, an explicit
  // Hermes path or a machine without agent access.
  expect(await inventory.read(box)).toBeNull()
  expect(openSession).toHaveBeenCalledTimes(1)
  expect(notes.of({ ...box, host: 'other.lan' })).toEqual({})
  expect(notes.of({ ...box, remoteHermesPath: '/opt/hermes' })).toEqual({})
  expect(notes.of({ ...box, agentExec: false })).toEqual({})

  answer = 'HERMES_PRESENT\n'
  vi.advanceTimersByTime(10 * 60_000)
  expect(await inventory.read(box)).not.toBeNull()
  expect(sshRosterCache.get('box')).toEqual(['default', 'coder'])
  expect(notes.of(box)).toEqual({})
})

it('a host that did not answer the question stays an agent machine', async () => {
  for (const presence of [() => 'motd\n', () => Promise.reject(new Error('Connection reset')) as never]) {
    evictConnectionCaches('box')
    const { inventory, notes } = rig(presence)

    expect(await inventory.read(box)).not.toBeNull()
    expect(notes.of(box)).toEqual({})
  }
})

it('an agent created on a connected ssh machine is listed on the next read, over no new ssh session', async () => {
  vi.useFakeTimers()
  let connected: null | (() => Promise<unknown>) = null
  const { announceRoster, inventory, openSession } = rig(() => 'HERMES_PRESENT\n', () => connected?.() ?? null)

  await inventory.read(box)
  announceRoster.mockClear()
  connected = async () => ({ profiles: [{ name: 'default' }, { name: 'coder' }, { name: 'ruby' }] })
  await inventory.read(box)

  expect(sshRosterCache.get('box')).toEqual(['default', 'coder', 'ruby'])
  expect(announceRoster).toHaveBeenCalledTimes(1)
  await inventory.read(box)
  expect(announceRoster).toHaveBeenCalledTimes(1)

  // It stops answering: its agents stay, and later reads do not wait for it again right away.
  const refused = vi.fn(() => Promise.reject(new Error('ECONNREFUSED')))
  connected = refused
  await inventory.read(box)
  await inventory.read(box)
  expect(refused).toHaveBeenCalledTimes(1)
  expect(sshRosterCache.get('box')).toEqual(['default', 'coder', 'ruby'])
  expect(openSession).toHaveBeenCalledTimes(1)
})

it('does not add a default row beside an isolated profile', () => {
  expect(profileNamesFromApi({ profiles: [{ name: 'stuart' }], isolated_profile: 'stuart' })).toEqual(['stuart'])
})

it('still adds default for a backend that does not report isolation', () => {
  const profiles = [{ name: 'stuart' }]

  expect(profileNamesFromApi({ profiles })).toEqual(['default', 'stuart'])
  expect(profileNamesFromApi({ profiles, isolated_profile: null })).toEqual(['default', 'stuart'])
})
