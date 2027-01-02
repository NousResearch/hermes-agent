import { Terminal } from '@xterm/xterm'
import { expect, it, vi } from 'vitest'

import { createSessionAttemptController } from './terminal-session-attempt'

const written = (term: Terminal, data = '') => new Promise<void>(resolve => term.write(data, resolve))

const rows = (term: Terminal) =>
  Array.from({ length: term.buffer.active.length }, (_, i) => term.buffer.active.getLine(i)?.translateToString(true))

// `exec vim`, then the process is killed: the shell is gone and the terminal is still in vim's modes.
it('keeps a killed full-screen program readable until Enter, then starts the new shell in a normal terminal', async () => {
  const term = new Terminal({ allowProposedApi: true, cols: 80, rows: 24 })
  let exit: (value: { code: null | number; signal: null | string }) => void = () => {}
  const start = vi.fn(async () => ({ id: `pty-${start.mock.calls.length}`, shell: 'bash' }))

  const controller = createSessionAttemptController('tab', {
    isDisposed: () => false,
    isReplayingHistory: () => false,
    onStarted: () => {},
    resolveCwd: () => '/work',
    restoreHistory: () => {},
    sessionIdRef: { current: null },
    setStatus: () => {},
    term,
    terminalApi: {
      attach: async () => true,
      dispose: async () => true,
      onData: () => () => {},
      onExit: (_id: string, callback: typeof exit) => {
        exit = callback

        return () => {}
      },
      start
    } as never,
    writeOutput: () => {}
  })

  await written(term, 'user@host:~$ exec vim notes.md\r\n')
  controller.start()
  await vi.waitFor(() => expect(start).toHaveBeenCalledOnce())
  await written(term, '\x1b[?1049h\x1b[H\x1b[2J# notes\x1b[?1002h\x1b[?1006h\x1b[?2004h\x1b[?1h')

  exit({ code: 0, signal: '9' })
  await written(term)
  expect(term.buffer.active.type).toBe('alternate')
  expect(rows(term)).toContain('# notes')

  controller.input('\r')
  await vi.waitFor(() => expect(start).toHaveBeenCalledTimes(2))
  await written(term, 'user@host:~$ ')
  expect(term.buffer.active.type).toBe('normal')
  expect(term.modes).toMatchObject({
    applicationCursorKeysMode: false,
    bracketedPasteMode: false,
    mouseTrackingMode: 'none'
  })
  expect(rows(term).filter(Boolean)).toEqual(['user@host:~$ exec vim notes.md', 'user@host:~$ '])
  term.dispose()
})
