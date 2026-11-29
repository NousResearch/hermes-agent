import { beforeEach, expect, it, vi } from 'vitest'

import { createSlashHandler } from '../app/createSlashHandler.js'
import { getUiState, patchUiState, resetUiState } from '../app/uiStore.js'

const flush = () => new Promise(resolve => setImmediate(resolve))

function run(cmd: string) {
  resetUiState()
  patchUiState({ sid: 'owner' })

  const request = vi.fn(async (_method: string, params: any) => ({ key: params?.key, value: params?.value }))
  const sys = vi.fn()

  const slash = createSlashHandler({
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
  } as any)

  slash(cmd)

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

beforeEach(() => resetUiState())

it.each([
  ['/verbose focus on', '/focus on'],
  ['/verbose focus', '/focus'],
  ['/verbose focus status', '/focus status'],
  ['/verbose density on', '/density on'],
  ['/verbose density', '/density'],
  ['/verbose details expanded', '/details expanded'],
  ['/verbose details tools hidden', '/details tools hidden'],
  ['/verbose details', '/details']
])('%s does exactly what %s does', async (merged, legacy) => {
  const after = await run(merged)()
  const before = await run(legacy)()

  expect(after).toEqual(before)
  expect(after.calls.length + after.notices.length).toBeGreaterThan(0)
})

it('bare /verbose still cycles and a level word still sets the tool-progress mode', async () => {
  const cycle = await run('/verbose')()
  const level = await run('/verbose all')()

  expect(cycle.calls).toEqual([['config.set', { key: 'verbose', session_id: 'owner', value: 'cycle' }]])
  expect(level.calls).toEqual([['config.set', { key: 'verbose', session_id: 'owner', value: 'all' }]])
})
