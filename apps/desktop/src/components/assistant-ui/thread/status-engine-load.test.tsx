import { act, cleanup, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'
import { queryClient } from '@/lib/query-client'
import { $localModelsEnabled } from '@/store/local-models-flag'
import { localModelsKey, localModelsOwner } from '@/store/local-runtime-jobs'
import { $activeSessionId, $currentModel, $currentProvider, $turnStartedAt } from '@/store/session'
import type { LocalEngineModel, LocalEngineView } from '@/types/local-engines'

import { ResponseLoadingIndicator } from './status'

const { listLocalEngines, getLocalModelsStatus } = vi.hoisted(() => ({
  getLocalModelsStatus: vi.fn(),
  listLocalEngines: vi.fn()
}))

vi.mock('@/api/local-models', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  listLocalEngines
}))
vi.mock('@/hermes', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  getLocalModelsStatus
}))

function engineView(state: LocalEngineModel['state']): LocalEngineView {
  return {
    availability: null,
    can_add_models: false,
    display_name: 'Strata',
    models: [
      {
        context_length: null,
        detail: null,
        display_name: 'q',
        id: 'q',
        qualified_id: 'strata:q',
        size_bytes: null,
        state,
        vision: null
      }
    ],
    name: 'strata',
    status: null
  }
}

function renderIndicator() {
  return render(
    <I18nProvider configClient={null} initialLocale="en">
      <ResponseLoadingIndicator />
    </I18nProvider>
  )
}

function useModel(provider: string, model: string): void {
  $currentProvider.set(provider)
  $currentModel.set(model)
}

describe('ResponseLoadingIndicator engine model load', () => {
  beforeEach(() => {
    $localModelsEnabled.set(true)
    $activeSessionId.set('session-a')
    $turnStartedAt.set(Date.now())
    getLocalModelsStatus.mockResolvedValue({ loading: {} })
  })

  afterEach(() => {
    cleanup()
    queryClient.clear()
    vi.clearAllMocks()
    $activeSessionId.set(null)
    $turnStartedAt.set(null)
    $currentModel.set('')
    $currentProvider.set('')
  })

  it('names the load of a plugin-engine model while its engine reports loading', async () => {
    listLocalEngines.mockResolvedValue({ engines: [engineView('loading')] })
    useModel('llamacpp', 'strata:q')
    renderIndicator()

    expect(await screen.findByText('Loading strata:q into memory')).toBeTruthy()
  })

  it('shows no load text once the engine model is loaded', async () => {
    listLocalEngines.mockResolvedValue({ engines: [engineView('loaded')] })
    useModel('llamacpp', 'strata:q')
    renderIndicator()

    await waitFor(() => expect(listLocalEngines).toHaveBeenCalled())
    await act(async () => undefined)
    expect(screen.queryByText(/into memory/)).toBeNull()
  })

  it('does not read the engines list for a bare llama.cpp model', async () => {
    useModel('llamacpp', 'Qwen3.6-27B-UD-Q4_K_XL')
    renderIndicator()

    await waitFor(() => expect(getLocalModelsStatus).toHaveBeenCalled())
    expect(listLocalEngines).not.toHaveBeenCalled()
  })

  it('does not read the engines list for another provider, however the model id looks', async () => {
    useModel('nous', 'strata:q')
    renderIndicator()

    await act(async () => undefined)
    expect(listLocalEngines).not.toHaveBeenCalled()
  })

  it('ignores a colon-bearing id the engines list does not know and keeps the /status path', async () => {
    listLocalEngines.mockResolvedValue({ engines: [engineView('loading')] })
    getLocalModelsStatus.mockResolvedValue({ loading: { 'qwen3:8b': { percent: 40, stage: 'load', value: 0.4 } } })
    useModel('llamacpp', 'qwen3:8b')
    renderIndicator()

    expect(await screen.findByText('Loading qwen3:8b into memory')).toBeTruthy()
    expect(await screen.findByText('40%')).toBeTruthy()
    expect(queryClient.getQueryData(localModelsKey(localModelsOwner(), 'engines'))).toBeDefined()
  })
})
