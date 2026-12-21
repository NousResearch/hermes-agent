// @vitest-environment jsdom
import { Terminal } from '@xterm/xterm'
import { describe, expect, it, vi } from 'vitest'

import { trackTerminalCwd } from './cwd-tracking'

describe('trackTerminalCwd', () => {
  it('drops a probe answer that lands after a newer OSC 7 report', async () => {
    const term = new Terminal({ allowProposedApi: true })
    let answer: (cwd: string) => void = () => {}
    const cwd = vi.fn(() => new Promise<string>(resolve => (answer = resolve)))
    const onChange = vi.fn()

    const tracker = trackTerminalCwd('t1', {
      getSessionId: () => 's1',
      lastObservedCwdRef: { current: null },
      onChange,
      term,
      terminalApi: { cwd } as unknown as Window['hermesDesktop']['terminal']
    })

    tracker.probe()
    await new Promise<void>(resolve => term.write('\x1b]7;file://host/new\x07', resolve))
    answer('/old')
    await Promise.resolve()

    expect(onChange.mock.calls).toEqual([['/new']])
  })
})
