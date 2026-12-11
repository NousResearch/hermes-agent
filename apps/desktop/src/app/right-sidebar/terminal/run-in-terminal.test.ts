// @vitest-environment jsdom
import { afterEach, expect, it } from 'vitest'

import type { DesktopConnectionsRegistry } from '@/global'
import { $connectionsRegistry } from '@/store/connections'

import { $terminalInjection } from '../store'

import { runInTerminal } from './run-in-terminal'
import { $activeTerminal, $activeTerminalId, $terminals } from './terminals'

const registry: DesktopConnectionsRegistry = {
  connections: [
    { id: 'local', kind: 'local', label: 'This device', tokenPreview: null, tokenSet: false },
    {
      id: 'homelab',
      kind: 'remote',
      label: 'Homelab',
      tokenPreview: null,
      tokenSet: false,
      url: 'https://homelab.example'
    }
  ],
  primary: 'homelab',
  secureTokenStorage: true,
  version: 2
}

afterEach(() => {
  $terminals.set([])
  $activeTerminalId.set(null)
  $terminalInjection.set(null)
  delete (window as { hermesDesktop?: unknown }).hermesDesktop
})

it('a provider disconnect for This device runs in a This device shell, never in the remote tab in front', () => {
  ;(window as { hermesDesktop?: unknown }).hermesDesktop = { terminal: {} }
  $connectionsRegistry.set(registry)
  $terminals.set([{ auto: true, connectionId: 'homelab', cwd: '', id: 'remote-tab', kind: 'user', title: 'bash' }])
  $activeTerminalId.set('remote-tab')

  expect(runInTerminal('rm -f ~/.claude/.credentials.json', 'local')).toBe(true)

  // The tab in front is now one on This device, and the queued command names that machine.
  expect($activeTerminal.get()?.connectionId).toBe('local')
  expect($terminalInjection.get()).toEqual({ command: 'rm -f ~/.claude/.credentials.json', connectionId: 'local' })
  expect($terminals.get().find(term => term.id === 'remote-tab')?.connectionId).toBe('homelab')
})
