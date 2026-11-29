import { beforeEach, expect, it, vi } from 'vitest'

import { createSlashHandler } from '../app/createSlashHandler.js'
import { getUiState, patchUiState, resetUiState } from '../app/uiStore.js'

const flush = () => new Promise(resolve => setImmediate(resolve))

function harness() {
  const request = vi.fn(async (method: string, params: any) =>
    method === 'slash.exec' ? { output: `ran ${params.command}` } : { key: params?.key, value: params?.value }
  )

  const sys = vi.fn()

  const slash = createSlashHandler({
    composer: { enqueue: vi.fn() },
    gateway: { gw: { isCanonical: false, request }, rpc: request },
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

  return { notices: () => sys.mock.calls.map(([text]) => String(text)), request, slash }
}

beforeEach(() => {
  resetUiState()
  patchUiState({ sid: 'owner' })
})

it('/statusbar battery and /statusbar indicator do what /battery and /indicator do', async () => {
  const folded = harness()
  folded.slash('/statusbar battery on')
  folded.slash('/statusbar indicator emoji')
  await flush()
  const foldedState = { battery: getUiState().battery, indicatorStyle: getUiState().indicatorStyle }

  resetUiState()
  patchUiState({ sid: 'owner' })
  const plain = harness()
  plain.slash('/battery on')
  plain.slash('/indicator emoji')
  await flush()

  const sets = (h: ReturnType<typeof harness>) => h.request.mock.calls.filter(([m]) => m === 'config.set')
  expect(sets(folded)).toEqual(sets(plain))
  expect(folded.notices()).toEqual(plain.notices())
  expect(foldedState).toEqual({ battery: true, indicatorStyle: 'emoji' })
  expect(getUiState().statusBar).not.toBe('off') // the status bar itself was never toggled
})

it('/model --runtime runs on the backend instead of switching the model', async () => {
  const { notices, request, slash } = harness()
  slash('/model --runtime codex_app_server')
  await flush()

  expect(request.mock.calls.filter(([m]) => m === 'slash.exec' || m === 'config.set')).toEqual([
    ['slash.exec', { command: 'model --runtime codex_app_server', session_id: 'owner' }]
  ])
  expect(notices()).toEqual(['ran model --runtime codex_app_server'])
})
