// @vitest-environment jsdom
import { afterEach, expect, it, vi } from 'vitest'

import { trackTerminalCommand } from './command-tracking'
import {
  $terminalCommands,
  $terminals,
  closeAllTerminals,
  createTerminal,
  renameTerminal,
  reportTerminalShell,
  terminalLabel
} from './terminals'

const STORAGE_KEY = 'hermes.desktop.terminals.v1'

afterEach(() => {
  vi.useRealTimers()
  closeAllTerminals()
})

it('names a tab after its command until that ends, without polling, persisting or renaming a named tab', async () => {
  vi.useFakeTimers()
  const id = createTerminal('/repo')
  reportTerminalShell(id, 'bash')
  const label = () => terminalLabel($terminals.get().find(term => term.id === id)!, $terminalCommands.get()[id])
  const foregroundCommand = vi.fn<() => Promise<null | string>>().mockResolvedValue('sleep')
  const terminalApi = { foregroundCommand } as unknown as Window['hermesDesktop']['terminal']
  const tracker = trackTerminalCommand(id, { getSessionId: () => 'pty-1', terminalApi })

  // Another window saved its own list: a name coming and going must not write over it.
  window.localStorage.setItem(STORAGE_KEY, 'saved by another window')

  // Enter alone starts a command that prints nothing.
  tracker.input('\r')
  await vi.runAllTimersAsync()
  expect(label()).toBe('sleep')
  await vi.advanceTimersByTimeAsync(60_000)
  expect(foregroundCommand).toHaveBeenCalledTimes(1)

  foregroundCommand.mockResolvedValue(null)
  tracker.output()
  await vi.runAllTimersAsync()
  expect(label()).toBe('bash')
  expect(window.localStorage.getItem(STORAGE_KEY)).toBe('saved by another window')

  foregroundCommand.mockResolvedValue('sleep')
  tracker.input('\r')
  await vi.runAllTimersAsync()
  renameTerminal(id, 'server')
  expect(label()).toBe('server')
  $terminals.set($terminals.get().map(term => ({ ...term, auto: true, title: 'bash' })))

  // The prompt that comes back is a burst of output, and one question.
  foregroundCommand.mockResolvedValue(null)
  tracker.output()
  tracker.output()
  await vi.runAllTimersAsync()
  expect(label()).toBe('bash')
  expect(foregroundCommand).toHaveBeenCalledTimes(4)
})
