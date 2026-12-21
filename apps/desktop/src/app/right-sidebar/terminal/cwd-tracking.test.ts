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

  it("keeps a click's own read when a background probe starts during it", async () => {
    const term = new Terminal({ allowProposedApi: true })
    const answers: Array<(cwd: string) => void> = []
    const cwd = vi.fn(() => new Promise<string>(resolve => answers.push(resolve)))
    const onChange = vi.fn()

    const tracker = trackTerminalCwd('t2', {
      getSessionId: () => 's2',
      lastObservedCwdRef: { current: null },
      onChange,
      term,
      terminalApi: { cwd } as unknown as Window['hermesDesktop']['terminal']
    })

    const click = tracker.current()
    tracker.probe()
    answers[0]('/moved')

    await expect(click).resolves.toBe('/moved')
    // The newer probe failing does not block the click's answer from being recorded.
    answers[1]('')
    await Promise.resolve()
    expect(onChange.mock.calls).toEqual([['/moved']])
  })

  it('falls back to the OSC cwd only when the cwd was never readable', async () => {
    const term = new Terminal({ allowProposedApi: true })
    const answers = ['', '/a', '']
    const cwd = vi.fn(async () => answers.shift() ?? '')

    const tracker = trackTerminalCwd('t3', {
      getSessionId: () => 's3',
      lastObservedCwdRef: { current: null },
      term,
      terminalApi: { cwd } as unknown as Window['hermesDesktop']['terminal']
    })

    await new Promise<void>(resolve => term.write('\x1b]7;file://host/b\x07', resolve))
    await expect(tracker.current()).resolves.toBe('/b')
    await expect(tracker.current()).resolves.toBe('/a')
    // Reads work here, so a failed one confirms nothing (the prompt's report may be stale).
    await expect(tracker.current()).resolves.toBeNull()
  })
})
