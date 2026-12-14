import { beforeEach, expect, it, vi } from 'vitest'

import { createSlashHandler } from '../app/createSlashHandler.js'
import { densityCommand, detailsCommand, focusCommand } from '../app/slash/commands/display.js'
import type { SlashCommand } from '../app/slash/types.js'
import { getUiState, patchUiState, resetUiState } from '../app/uiStore.js'

const flush = () => new Promise(resolve => setImmediate(resolve))

/** Types `cmd`, or with `entry` runs that display.ts handler directly with `cmd` as its argument
 *  (the bare /focus /details /density names are retired; the handlers are reached only via /verbose). */
function run(cmd: string, entry?: SlashCommand) {
  resetUiState()
  patchUiState({ sid: 'owner' })

  const request = vi.fn(async (_method: string, params: any) => ({ key: params?.key, value: params?.value }))
  const sys = vi.fn()

  const ctx = {
    composer: { enqueue: vi.fn() },
    gateway: { gw: { isCanonical: true, request }, rpc: request },
    local: { getHistoryItems: () => [], getLastUserMsg: () => '', maybeWarn: vi.fn() },
    session: { resumeById: vi.fn() },
    slashFlightRef: { current: 0 },
    transcript: {
      page: vi.fn(),
      panel: vi.fn(),
      send: vi.fn(),
      setHistoryItems: vi.fn(),
      sys,
      trimLastExchange: (x: unknown[]) => x
    }
  } as any

  const slash = createSlashHandler(ctx)

  if (entry) {
    const guarded = (fn: (r: unknown) => void) => (r: unknown) => r && fn(r)
    entry.run(
      cmd,
      {
        ...ctx,
        flight: 1,
        guarded,
        guardedErr: vi.fn(),
        offers: () => true,
        sid: 'owner',
        stale: () => false,
        ui: getUiState()
      } as any,
      `/${entry.name} ${cmd}`
    )
  } else {
    slash(cmd)
  }

  return async () => {
    await flush()
    const { compact, detailsMode, focusView, sections } = getUiState()

    return {
      // The usage counter records the typed name (`verbose` vs `focus`); only the effect must match.
      calls: request.mock.calls
        .filter(([method]) => method !== 'shared_metrics.slash_command')
        .map(([method, params]) => [method, params]),
      notices: sys.mock.calls.map(([text]) => String(text)),
      ui: { compact, detailsMode, focusView, sections }
    }
  }
}

const HANDLERS: Record<string, SlashCommand> = { density: densityCommand, details: detailsCommand, focus: focusCommand }

beforeEach(() => resetUiState())

it.each([
  ['/verbose focus on', 'focus', 'on'],
  ['/verbose focus', 'focus', ''],
  ['/verbose focus status', 'focus', 'status'],
  ['/verbose density on', 'density', 'on'],
  ['/verbose density', 'density', ''],
  ['/verbose details expanded', 'details', 'expanded'],
  ['/verbose details tools hidden', 'details', 'tools hidden'],
  ['/verbose details', 'details', '']
])('%s does exactly what the %s handler does with that argument', async (merged, name, arg) => {
  const after = await run(merged)()
  const before = await run(arg, HANDLERS[name])()

  expect(after).toEqual(before)
  expect(after.calls.length + after.notices.length).toBeGreaterThan(0)
})

it('bare /verbose still cycles and a level word still sets the tool-progress mode', async () => {
  const cycle = await run('/verbose')()
  const level = await run('/verbose all')()

  expect(cycle.calls).toEqual([['config.set', { key: 'verbose', session_id: 'owner', value: 'cycle' }]])
  expect(level.calls).toEqual([['config.set', { key: 'verbose', session_id: 'owner', value: 'all' }]])
})
