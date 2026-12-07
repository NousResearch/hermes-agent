// @vitest-environment jsdom
import { beforeEach, describe, expect, it, vi } from 'vitest'

import { setApiRequestConnection, setApiRequestProfile } from './client'
import {
  activateEngineModel,
  addEngineModel,
  ejectEngineModel,
  getEngineAddModelForm,
  listLocalEngines,
  loadEngineModel,
  localEngineServer,
  removeEngineModel
} from './local-models'

const api = (): ReturnType<typeof vi.fn> => vi.mocked(window.hermesDesktop.api)

beforeEach((): void => {
  Object.defineProperty(window, 'hermesDesktop', {
    configurable: true,
    value: { api: vi.fn().mockResolvedValue({}) }
  })
  setApiRequestConnection(null)
  setApiRequestProfile('work')
})

describe('local engine wrappers', () => {
  it.each([
    ['listLocalEngines', (): unknown => listLocalEngines(), 'GET', '/api/local-models/engines', undefined],
    [
      'localEngineServer',
      (): unknown => localEngineServer('ollama', 'start'),
      'POST',
      '/api/local-models/engines/ollama/server',
      { action: 'start' }
    ],
    [
      'loadEngineModel',
      (): unknown => loadEngineModel('ollama', 'qwen3'),
      'POST',
      '/api/local-models/engines/ollama/models/qwen3/load',
      undefined
    ],
    [
      'ejectEngineModel',
      (): unknown => ejectEngineModel('ollama', 'qwen3'),
      'POST',
      '/api/local-models/engines/ollama/models/qwen3/eject',
      undefined
    ],
    [
      'activateEngineModel',
      (): unknown => activateEngineModel('ollama', 'qwen3'),
      'POST',
      '/api/local-models/engines/ollama/models/qwen3/activate',
      undefined
    ],
    [
      'getEngineAddModelForm',
      (): unknown => getEngineAddModelForm('ollama'),
      'GET',
      '/api/local-models/engines/ollama/add-model-form',
      undefined
    ],
    [
      'addEngineModel',
      (): unknown => addEngineModel('ollama', { name: 'qwen3', ctx: 4096 }),
      'POST',
      '/api/local-models/engines/ollama/models',
      { values: { name: 'qwen3', ctx: 4096 } }
    ],
    [
      'removeEngineModel',
      (): unknown => removeEngineModel('ollama', 'qwen3'),
      'DELETE',
      '/api/local-models/engines/ollama/models/qwen3',
      undefined
    ]
  ] as const)('%s hits the right route in the active profile', async (_name, call, method, path, body) => {
    await call()
    expect(api()).toHaveBeenCalledOnce()

    const [request] = api().mock.calls[0] as [Record<string, unknown>]

    expect(request).toMatchObject({ path, profile: 'work' })
    expect(request.method ?? 'GET').toBe(method)
    expect(request.body).toEqual(body)
  })

  it('pins every wrapper to an explicit scope instead of the ambient profile', async () => {
    const scope = { connectionId: 'background', profile: 'other' }

    await listLocalEngines(scope)
    await localEngineServer('ollama', 'stop', scope)
    await loadEngineModel('ollama', 'm', scope)
    await ejectEngineModel('ollama', 'm', scope)
    await activateEngineModel('ollama', 'm', scope)
    await getEngineAddModelForm('ollama', scope)
    await addEngineModel('ollama', {}, scope)
    await removeEngineModel('ollama', 'm', scope)

    expect(api()).toHaveBeenCalledTimes(8)

    for (const [request] of api().mock.calls) {
      expect(request).toMatchObject(scope)
    }
  })

  it('encodes engine names and model ids as single path segments', async () => {
    await loadEngineModel('lm studio', 'org/qwen3:q4 8b')
    await removeEngineModel('lm studio', 'org/qwen3:q4 8b')

    const paths: string[] = api().mock.calls.map(([request]) => (request as { path: string }).path)

    expect(paths).toEqual([
      '/api/local-models/engines/lm%20studio/models/org%2Fqwen3%3Aq4%208b/load',
      '/api/local-models/engines/lm%20studio/models/org%2Fqwen3%3Aq4%208b'
    ])
  })

  it('returns the backend payload untouched', async () => {
    api().mockResolvedValueOnce({ job_id: 'j7' })
    await expect(loadEngineModel('ollama', 'm')).resolves.toEqual({ job_id: 'j7' })
    api().mockResolvedValueOnce({ form: null })
    await expect(getEngineAddModelForm('ollama')).resolves.toEqual({ form: null })
  })
})
