import { describe, expect, it } from 'vitest'

import { connectionMachineName, isMachineDisplayName, qualifiedAgentLabel } from '@/lib/machine-label'

import { connectionDisplayLabel, displayName } from './labels'
import { indexAliasRoutes } from './routing'
import type { RosterRow } from './types'

const row = (patch: Partial<RosterRow>): Partial<RosterRow> => ({ name: 'default', ...patch })

describe('machine display names', () => {
  it('accepts a real machine name and rejects the generic title and addresses', () => {
    expect(isMachineDisplayName('Spark')).toBe(true)
    expect(isMachineDisplayName('  Studio Mac  ')).toBe(true)
    expect(isMachineDisplayName('This device')).toBe(false)
    expect(isMachineDisplayName('localhost')).toBe(false)
    expect(isMachineDisplayName('127.0.0.1')).toBe(false)
    expect(isMachineDisplayName('10.0.0.5:9119')).toBe(false)
    expect(isMachineDisplayName('http://spark.example.test')).toBe(false)
    expect(isMachineDisplayName('box.example.com')).toBe(false)
    expect(isMachineDisplayName('spark.tailnet-1234.ts.net')).toBe(false)
    expect(isMachineDisplayName('teknium@vps')).toBe(false)
    expect(isMachineDisplayName('[::1]')).toBe(false)
    expect(isMachineDisplayName('2001:db8::1')).toBe(false)
    expect(isMachineDisplayName('')).toBe(false)
    expect(isMachineDisplayName(null)).toBe(false)
  })
})

describe('displayName inherits a real machine name for the default bot', () => {
  it('names the landing machine’s default bot after the machine', () => {
    expect(displayName(row({ connectionLabel: 'Spark' }), null)).toBe('Spark')
    // The same rule applies to a remote machine's row, not only `remoteSource` thin rows.
    expect(displayName(row({ connectionLabel: 'Spark', remoteSource: true }), null)).toBe('Spark')
  })

  it('leaves the untouched default as Hermes on a generic or address/host-derived label', () => {
    expect(displayName(row({ connectionLabel: 'This device' }), null)).toBe('Hermes')
    expect(displayName(row({ connectionLabel: '10.0.0.5:9119', remoteSource: true }), null)).toBe('Hermes')
    expect(displayName(row({ connectionLabel: 'box.example.com' }), null)).toBe('Hermes')
    expect(displayName(row({ connectionLabel: 'spark.tailnet-1234.ts.net' }), null)).toBe('Hermes')
    expect(displayName(row({ connectionLabel: 'teknium@vps' }), null)).toBe('Hermes')
    expect(displayName(row({}))).toBe('Hermes')
  })
  it('never lets a machine name replace an explicit title, display name, or alias', () => {
    expect(displayName(row({ connectionLabel: 'Spark' }), { title: 'Concierge' })).toBe('Concierge')
    expect(displayName(row({ connectionLabel: 'Spark', display_name: 'Home' }), null)).toBe('Home')
    expect(displayName(row({ connectionLabel: 'Spark', title: 'Nova' }), null)).toBe('Nova')
  })

  it('leaves a named profile alone', () => {
    expect(displayName(row({ connectionLabel: 'Spark', name: 'research' }), null)).toBe('Research')
  })

  it('lets a remote viewer’s connection label and alias identity override machine-synthesized display_name', () => {
    expect(
      displayName(
        row({
          connectionLabel: 'Prod',
          display_name: 'Spark',
          display_name_from_machine: true,
          remoteSource: true
        }),
        null
      )
    ).toBe('Prod')
    indexAliasRoutes([{ connectionId: 'c-spark', mode: 'remote', profile: 'moxie', targetProfile: 'default' }])
    try {
      expect(
        displayName(
          row({
            connectionId: 'c-spark',
            connectionLabel: 'Spark',
            display_name: 'Spark',
            display_name_from_machine: true
          }),
          null
        )
      ).toBe('Moxie')
    } finally {
      indexAliasRoutes([])
    }
  })

  it('matches host addresses and qualified labels case-insensitively', () => {
    expect(
      connectionMachineName({
        connectionId: 'c1',
        connections: [{ id: 'c1', host: 'mybox', label: 'MYBOX' }],
        isActiveConnection: false
      })
    ).toBeUndefined()
    expect(qualifiedAgentLabel('spark', 'Spark')).toBe('spark')
    expect(qualifiedAgentLabel('Coder', 'Spark')).toBe('Coder · Spark')
  })
})

describe('connectionDisplayLabel', () => {
  it("names the shell's unrenamed local connection in the reader's language", () => {
    expect(connectionDisplayLabel('local', 'This device', 'Это устройство')).toBe('Это устройство')
    expect(connectionDisplayLabel('local', '', 'Это устройство')).toBe('Это устройство')
  })

  it('keeps a renamed or remote connection as the registry names it', () => {
    expect(connectionDisplayLabel('local', 'Studio Mac', 'Это устройство')).toBe('Studio Mac')
    expect(connectionDisplayLabel('remote-1', 'This device', 'Это устройство')).toBe('This device')
    expect(connectionDisplayLabel('remote-1', undefined, 'Это устройство')).toBe('')
  })
})
