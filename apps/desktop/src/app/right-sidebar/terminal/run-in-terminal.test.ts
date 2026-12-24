// @vitest-environment jsdom
import { afterEach, expect, it } from 'vitest'

import { isRunnableShellFence } from '@/components/chat/shell-fence'
import type { DesktopConnectionsRegistry } from '@/global'
import { $connectionsRegistry } from '@/store/connections'

import { $terminalInjection } from '../store'

import { runInNewTerminal, runInTerminal, sendWhenPasteReady, terminalReaches } from './run-in-terminal'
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
  delete document.documentElement.dataset.hermesDesktopHost
})

it('a provider disconnect for This device runs in a This device shell, never in the remote tab in front', () => {
  ;(window as { hermesDesktop?: unknown }).hermesDesktop = { terminal: {} }
  $connectionsRegistry.set(registry)
  $terminals.set([{ auto: true, connectionId: 'homelab', cwd: '', id: 'remote-tab', kind: 'user', title: 'bash' }])
  $activeTerminalId.set('remote-tab')

  expect(runInTerminal('rm -f ~/.claude/.credentials.json', 'local')).toBe(true)

  // The tab in front is now one on This device, and the queued command names that machine.
  expect($activeTerminal.get()?.connectionId).toBe('local')
  expect($terminalInjection.get()).toEqual({
    command: 'rm -f ~/.claude/.credentials.json',
    terminalId: $activeTerminal.get()?.id
  })
  expect($terminals.get().find(term => term.id === 'remote-tab')?.connectionId).toBe('homelab')
})

it('a disconnect is queued for the one tab it picked, not whichever same-machine tab is in front', () => {
  ;(window as { hermesDesktop?: unknown }).hermesDesktop = { terminal: {} }
  $connectionsRegistry.set(registry)
  $terminals.set([
    { auto: true, connectionId: 'homelab', cwd: '', id: 'idle', kind: 'user', title: 'bash' },
    { auto: true, connectionId: 'homelab', cwd: '', id: 'busy', kind: 'user', title: 'vim' }
  ])
  $activeTerminalId.set('busy')

  expect(runInTerminal('external logout', 'homelab')).toBe(true)
  expect($terminalInjection.get()).toEqual({ command: 'external logout', terminalId: $activeTerminalId.get() })
})

it('the Webapp runs a disconnect on the settings machine through its relay, never in the tab in front on another', () => {
  document.documentElement.dataset.hermesDesktopHost = 'browser'
  ;(window as { hermesDesktop?: unknown }).hermesDesktop = { terminal: {} }
  $terminals.set([{ auto: true, connectionId: 'mini', cwd: '', id: 'mini-tab', kind: 'user', title: 'bash' }])
  $activeTerminalId.set('mini-tab')

  expect(terminalReaches('homelab', null, registry)).toBe(true)
  expect(runInTerminal('external logout', 'homelab')).toBe(true)

  const picked = $activeTerminal.get()

  expect(picked?.id).not.toBe('mini-tab')
  expect(picked?.connectionId).toBe('homelab')
  expect($terminalInjection.get()).toEqual({ command: 'external logout', terminalId: picked?.id })
})

it('Run on a chat shell fence opens its own tab, and a multi-line script reaches the shell as one paste', () => {
  ;(window as { hermesDesktop?: unknown }).hermesDesktop = { terminal: {} }
  $terminals.set([{ auto: true, cwd: '', id: 'busy-tab', kind: 'user', title: 'vim' }])
  $activeTerminalId.set('busy-tab')

  expect(runInNewTerminal('cd app\nnpm install\n', { cwd: '/work' })).toBe(true)
  const queued = $terminalInjection.get()
  // A new tab is in front and the command is queued for it, never for the tab that was busy.
  expect(queued?.terminalId).toBe($activeTerminalId.get())
  expect(queued?.terminalId).not.toBe('busy-tab')

  // A fresh shell has not asked for bracketed paste yet: the script waits for it, then goes as one entry.
  let parsed = () => {}
  const term = { modes: { bracketedPasteMode: false }, onWriteParsed: (cb: () => void) => ((parsed = cb), { dispose() {} }) }
  const sent: string[] = []
  sendWhenPasteReady(term, queued!.command, data => sent.push(data))
  expect(sent).toEqual([])
  term.modes.bracketedPasteMode = true
  parsed()
  expect(sent).toEqual(['\x1b[200~cd app\rnpm install\x1b[201~\r'])

  // One line is sent exactly as typed, bracketed paste or not (the provider-disconnect path).
  const single: string[] = []
  sendWhenPasteReady(term, 'claude logout', data => single.push(data))
  expect(single).toEqual(['claude logout\r'])
})

it('only shell fences whose text is exactly what would run get a Run control', () => {
  expect(isRunnableShellFence('bash', 'ls -la\npwd')).toBe(true)
  expect(isRunnableShellFence('Shell', 'echo hi')).toBe(true)
  expect(isRunnableShellFence('python', 'print(1)')).toBe(false)
  expect(isRunnableShellFence(undefined, 'ls')).toBe(false)
  expect(isRunnableShellFence('sh', '  \n ')).toBe(false)
  // An escape sequence or a bidi override makes the terminal act on something the fence does not show.
  expect(isRunnableShellFence('bash', 'echo ok\x1b[201~; rm -rf ~')).toBe(false)
  expect(isRunnableShellFence('bash', 'echo "\u202Ehello"')).toBe(false)
})
