import { PassThrough } from 'stream'

import { renderSync } from '@hermes/ink'
import { stripAnsi } from '@hermes/shared/ansi'
import React from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { patchUiState, resetUiState } from '../app/uiStore.js'
import { StatusRule } from '../components/appChrome.js'
import { Spinner } from '../components/thinking.js'
import { STATIC_BUSY_GLYPH } from '../lib/motion.js'
import { DEFAULT_THEME } from '../theme.js'

// `display.reduced_motion`: a screen reader
// re-announces the status line on every repaint, so a busy indicator must
// render ONE static glyph and arm NO frame timer. The animated default is the
// control case — the same component with the flag off still spins.

const mounted: Array<() => void> = []

const mount = (tree: React.ReactElement) => {
  const stdout = new PassThrough()
  const stdin = new PassThrough()
  const stderr = new PassThrough()

  let output = ''

  Object.assign(stdout, { columns: 80, isTTY: false, rows: 10 })
  Object.assign(stdin, { isTTY: false })
  Object.assign(stderr, { isTTY: false })
  stdout.on('data', chunk => {
    output += chunk.toString()
  })

  const instance = renderSync(tree, {
    patchConsole: false,
    stderr: stderr as unknown as NodeJS.WriteStream,
    stdin: stdin as unknown as NodeJS.ReadStream,
    stdout: stdout as unknown as NodeJS.WriteStream
  })

  mounted.push(() => {
    instance.unmount()
    instance.cleanup()
  })

  return () => stripAnsi(output)
}

const BRAILLE = /[\u2800-\u28ff]/

afterEach(() => {
  while (mounted.length) {
    mounted.pop()?.()
  }

  resetUiState()
  vi.restoreAllMocks()
  vi.unstubAllEnvs()
  vi.resetModules()
})

describe('reduced motion', () => {
  it('renders a static glyph and arms no frame timer for the thinking spinner', () => {
    patchUiState({ reducedMotion: true })

    const intervals = vi.spyOn(globalThis, 'setInterval')
    const output = mount(<Spinner color="white" />)

    expect(output()).toContain(STATIC_BUSY_GLYPH)
    expect(output()).not.toMatch(BRAILLE)
    expect(intervals).not.toHaveBeenCalled()
  })

  it('keeps the animated braille spinner when the flag is off', () => {
    patchUiState({ reducedMotion: false })

    const intervals = vi.spyOn(globalThis, 'setInterval')
    const output = mount(<Spinner color="white" />)

    expect(output()).toMatch(BRAILLE)
    expect(intervals).toHaveBeenCalled()
  })

  // The status bar is on screen the whole time, so one clock left at 1 s repaints it every second.
  it.each([true, false])('slows every clock in the status bar (busy: %s)', busy => {
    patchUiState({ reducedMotion: true })

    const intervals = vi.spyOn(globalThis, 'setInterval')
    const now = Date.now()

    mount(
      <StatusRule
        bgCount={0}
        busy={busy}
        cols={120}
        cwdLabel="~/repo"
        lastTurnEndedAt={now - 5_000}
        liveSessionCount={0}
        model="opus-4.8"
        sessionStartedAt={now - 60_000}
        status={busy ? 'running…' : 'ready'}
        statusColor={DEFAULT_THEME.color.ok}
        t={DEFAULT_THEME}
        turnStartedAt={busy ? now - 1_000 : null}
        usage={{ context_max: 200_000, context_percent: 25, context_used: 50_000, total: 50_000 }}
        voiceLabel=""
      />
    )

    const delays = intervals.mock.calls.map(call => call[1])

    expect(delays.length).toBeGreaterThan(0)
    expect(delays.filter(ms => (ms ?? 0) < 10_000)).toEqual([])
  })

  it('resolves HERMES_REDUCED_MOTION, then config.yaml, then the launcher verdict', async () => {
    const resolve = async (override: string, launcher: string, configured?: boolean) => {
      vi.resetModules()
      vi.stubEnv('HERMES_REDUCED_MOTION', override)
      vi.stubEnv('HERMES_TUI_REDUCED_MOTION', launcher)

      return (await import('../config/env.js')).resolveReducedMotion(configured)
    }

    expect(await resolve('0', '1', true)).toBe(false)
    expect(await resolve('1', '0', false)).toBe(true)
    expect(await resolve('', '1', false)).toBe(false)
    expect(await resolve('', '1')).toBe(true)
  })
})
