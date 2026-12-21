// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const logLine = vi.fn()

function parse(line: string) {
  const match = /^\[boot\] (\S+) \+(\d+)ms \((\d+)ms\)$/.exec(line)

  expect(match, line).not.toBeNull()

  return { label: match![1], sincePrevious: Number(match![2]), sinceStart: Number(match![3]) }
}

function lines() {
  return logLine.mock.calls.map(([line]) => parse(line as string))
}

async function loadBoot() {
  vi.resetModules()

  return import('./boot')
}

beforeEach(() => {
  vi.useFakeTimers()
  vi.setSystemTime(new Date('2026-12-02T00:00:00Z'))
  logLine.mockReset()
  ;(window as unknown as { hermesDesktop: { logLine: typeof logLine } }).hermesDesktop = { logLine }
})

afterEach(() => {
  vi.useRealTimers()
  delete (window as unknown as { hermesDesktop?: unknown }).hermesDesktop
})

describe('boot stage timings in desktop.log', () => {
  it('logs one line per phase change with non-decreasing elapsed times', async () => {
    const boot = await loadBoot()

    vi.advanceTimersByTime(40)
    boot.setDesktopBootStep({ phase: 'renderer.boot', message: 'boot', progress: 6 })
    vi.advanceTimersByTime(10)
    // Same phase again (progress update): no new line.
    boot.setDesktopBootStep({ phase: 'renderer.boot', message: 'boot', progress: 8 })
    vi.advanceTimersByTime(1200)
    boot.applyDesktopBootProgress({
      error: null,
      fakeMode: false,
      message: 'backend',
      phase: 'backend.ready',
      progress: 94,
      running: true,
      timestamp: 0
    })
    vi.advanceTimersByTime(300)
    boot.setDesktopBootStep({ phase: 'renderer.gateway.connect', message: 'connect', progress: 95 })
    vi.advanceTimersByTime(500)
    boot.setDesktopBootStep({ phase: 'renderer.config', message: 'config', progress: 97 })
    vi.advanceTimersByTime(15_000)
    boot.markDesktopBootSessionsLoaded()
    boot.markDesktopBootSessionsLoaded()
    vi.advanceTimersByTime(5)
    boot.completeDesktopBoot('ready')
    boot.completeDesktopBoot('ready')

    const logged = lines()

    expect(logged.map(line => line.label)).toEqual([
      'renderer.boot',
      'backend.ready',
      'renderer.gateway.connect',
      'renderer.config',
      'sessions.first-load',
      'renderer.ready'
    ])
    expect(logged.map(line => line.sincePrevious)).toEqual([40, 1210, 300, 500, 15_000, 5])
    expect(logged.map(line => line.sinceStart)).toEqual([40, 1250, 1550, 2050, 17_050, 17_055])

    for (let i = 1; i < logged.length; i += 1) {
      expect(logged[i].sinceStart).toBeGreaterThanOrEqual(logged[i - 1].sinceStart)
    }

    expect(logLine.mock.calls[4][0]).toBe('[boot] sessions.first-load +15000ms (17050ms)')
  })

  it('restarts the attempt clock on a retry and logs sessions once per attempt', async () => {
    const boot = await loadBoot()

    vi.advanceTimersByTime(100)
    boot.setDesktopBootStep({ phase: 'renderer.boot', message: 'boot', progress: 6 })
    boot.markDesktopBootSessionsLoaded()
    vi.advanceTimersByTime(200)
    boot.failDesktopBoot('dial failed')
    vi.advanceTimersByTime(1000)
    boot.resumeDesktopBootForRetry('retrying')
    vi.advanceTimersByTime(30)
    boot.setDesktopBootStep({ phase: 'renderer.boot', message: 'boot', progress: 6 })
    vi.advanceTimersByTime(70)
    boot.markDesktopBootSessionsLoaded()

    expect(logLine.mock.calls.map(([line]) => line)).toEqual([
      '[boot] renderer.boot +100ms (100ms)',
      '[boot] sessions.first-load +0ms (100ms)',
      '[boot] renderer.error +200ms (300ms)',
      '[boot] renderer.boot.retry +1000ms (0ms)',
      '[boot] renderer.boot +30ms (30ms)',
      '[boot] sessions.first-load +70ms (100ms)'
    ])
  })

  it('does nothing without the desktop log bridge', async () => {
    delete (window as unknown as { hermesDesktop?: unknown }).hermesDesktop
    const boot = await loadBoot()

    expect(() => {
      boot.setDesktopBootStep({ phase: 'renderer.boot', message: 'boot', progress: 6 })
      boot.markDesktopBootSessionsLoaded()
      boot.completeDesktopBoot('ready')
    }).not.toThrow()
    expect(logLine).not.toHaveBeenCalled()
  })

  it('never lets a failing log bridge change boot', async () => {
    logLine.mockImplementation(() => {
      throw new Error('IPC channel closed')
    })
    const boot = await loadBoot()
    const seen: string[] = []
    const stop = boot.$desktopBoot.listen(state => seen.push(state.phase))

    expect(() => {
      boot.setDesktopBootStep({ phase: 'renderer.boot', message: 'boot', progress: 6 })
      boot.markDesktopBootSessionsLoaded()
      boot.completeDesktopBoot('ready')
    }).not.toThrow()
    expect(seen).toEqual(['renderer.boot', 'renderer.ready'])
    stop()
  })
})
