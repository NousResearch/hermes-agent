import type { ModelOptionsResult } from '@hermes/shared'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, renderHook, waitFor } from '@testing-library/react'
import type { ReactNode } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { useSelectModelFamily } from '@/app/shell/model-picker/use-model-picker-filters'
import { useModelMenuController } from '@/app/shell/use-model-menu-controller'
import { getHermesConfig } from '@/hermes'
import { $modelPresets } from '@/store/model-presets'
import {
  $activeSessionId,
  $currentReasoningEffort,
  restoreComposerModelSelection,
  setComposerEffortPick,
  setCurrentModel,
  setCurrentModelSource,
  setCurrentProvider,
  setCurrentReasoningEffort,
  setDefaultReasoningEffort
} from '@/store/session'

import { useHermesConfig } from '../use-hermes-config'
import { useModelControls } from '../use-model-controls'

import { desktopSessionCreateParams } from './session-create-request'

vi.mock('@/hermes', async original => ({
  ...(await original<Record<string, unknown>>()),
  getHermesConfig: vi.fn(),
  getHermesConfigDefaults: vi.fn(async () => ({}))
}))
vi.mock('@/store/notifications', () => ({ dismissNotification: vi.fn(), notify: vi.fn(), notifyError: vi.fn() }))
vi.mock('@/store/profile', async original => ({
  ...(await original<Record<string, unknown>>()),
  ensureGatewayAgent: vi.fn(async () => undefined),
  ensureGatewayProfile: vi.fn(async () => undefined)
}))

const PROVIDER = 'lmstudio'
const QWEN = 'qwen4-35b'
const GEMMA = 'gemma-5'

// `agent.reasoning_overrides` sets Qwen to High; the profile default is Medium.
const catalog = {
  model: QWEN,
  provider: PROVIDER,
  providers: [
    {
      capabilities: {
        [GEMMA]: { fast: false, reasoning: true },
        [QWEN]: { configured_effort: 'high', fast: false, reasoning: true }
      },
      models: [QWEN, GEMMA],
      name: 'LM Studio',
      slug: PROVIDER
    }
  ]
} as unknown as ModelOptionsResult

async function mountComposer(sessionId: null | string = null) {
  $activeSessionId.set(sessionId)

  const queryClient = new QueryClient({ defaultOptions: { queries: { retry: false } } })

  const requestGateway = vi.fn(async (method: string, params?: Record<string, unknown>) =>
    method === 'model.options' ? catalog : { value: params?.value }
  )

  const { result } = renderHook(
    () => {
      const config = useHermesConfig({ activeSessionIdRef: { current: sessionId } })
      const controls = useModelControls({ queryClient, requestGateway: requestGateway as never })

      const { controller, defaultEffort } = useModelMenuController({
        onSelectModel: controls.selectModel,
        requestGateway: requestGateway as never
      })

      const selectFamily = useSelectModelFamily({
        controller,
        defaultEffort,
        recordRecent: false,
        trackSelection: () => undefined
      })

      return { config, controller, defaultEffort, selectFamily }
    },
    {
      wrapper: ({ children }: { children: ReactNode }) => (
        <QueryClientProvider client={queryClient}>{children}</QueryClientProvider>
      )
    }
  )

  await act(async () => {
    await result.current.config.refreshHermesConfig()
  })
  await waitFor(() => expect(result.current.controller.current.model).toBeTruthy())

  return {
    requestGateway,
    result,
    pickEffort: (effort: string, model: string) =>
      act(async () => result.current.controller.setOptions({ effort }, { isActive: true, model, provider: PROVIDER })),
    pickModel: (model: string) =>
      act(async () => {
        await result.current.selectFamily({ id: model } as never, catalog.providers![0] as never)
      })
  }
}

const sentEffort = async () => (await desktopSessionCreateParams('')).reasoning_effort

beforeEach(() => {
  vi.mocked(getHermesConfig).mockResolvedValue({ agent: { reasoning_effort: 'medium' } } as never)
  setCurrentModel(QWEN)
  setCurrentProvider(PROVIDER)
  setCurrentModelSource('default')
})

afterEach(() => {
  cleanup()
  $activeSessionId.set(null)
  $modelPresets.set({})
  setCurrentModel('')
  setCurrentProvider('')
  setCurrentModelSource('')
  setComposerEffortPick(null)
  setCurrentReasoningEffort('')
  setDefaultReasoningEffort('')
  window.localStorage.clear()
})

// #168891: `reasoning_effort` on session.create pins the chat and beats
// `agent.reasoning_overrides`, so only a level the user chose may ride along.
describe('reasoning effort of a new chat', () => {
  it('is left to the backend when the composer only follows the profile default', async () => {
    await mountComposer()

    expect(await sentEffort()).toBeUndefined()
  })

  it('is left to the backend after picking a model without choosing a level', async () => {
    const { pickModel } = await mountComposer()
    await pickModel(QWEN)

    await expect(desktopSessionCreateParams('')).resolves.toMatchObject({ model: QWEN })
    expect(await sentEffort()).toBeUndefined()
    // An inherited level is not the user's setting for this model either.
    expect(Object.values($modelPresets.get()).map(preset => preset.effort)).toEqual([undefined])
  })

  it.each(['low', 'none'])('is the level the user chose (%s)', async effort => {
    const { pickEffort } = await mountComposer()
    await pickEffort(effort, QWEN)

    expect(await sentEffort()).toBe(effort)
  })

  it('does not carry a level chosen for another model', async () => {
    const { pickEffort, pickModel } = await mountComposer()
    await pickModel(GEMMA)
    await pickEffort('low', GEMMA)
    expect(await sentEffort()).toBe('low')

    await pickModel(QWEN)
    expect(await sentEffort()).toBeUndefined()

    // Gemma keeps its own remembered level.
    await pickModel(GEMMA)
    expect(await sentEffort()).toBe('low')
  })

  it('does not carry the level of the chat that was open', async () => {
    await mountComposer('live')
    // session.info mirrors the running chat's level into the composer.
    setCurrentReasoningEffort('xhigh')
    expect(await sentEffort()).toBeUndefined()

    restoreComposerModelSelection()
    expect($currentReasoningEffort.get()).toBe('')
  })

  it('keeps a level chosen in a running chat for the next chat with that model', async () => {
    const { pickEffort } = await mountComposer('live')
    await pickEffort('low', QWEN)
    setCurrentReasoningEffort('xhigh')
    restoreComposerModelSelection()

    expect($currentReasoningEffort.get()).toBe('low')
    expect(await sentEffort()).toBe('low')
  })

  it('drops a chosen level once new chats follow the Settings model again', async () => {
    const { pickEffort } = await mountComposer()
    await pickEffort('low', QWEN)
    setCurrentModelSource('default')

    expect(await sentEffort()).toBeUndefined()
  })

  // Omitting it would let the backend inherit Persistent, which some routes clamp to Max;
  // sent explicitly, the gateway refuses it and createGatewaySession retries with a safe level.
  it('still names an inherited Persistent, so an incapable route can refuse it', async () => {
    vi.mocked(getHermesConfig).mockResolvedValue({ agent: { reasoning_effort: 'persistent' } } as never)
    await mountComposer()

    expect(await sentEffort()).toBe('persistent')
  })

  it("applies the model's configured level when a running chat switches to it", async () => {
    setCurrentModel(GEMMA)
    const { pickModel, requestGateway, result } = await mountComposer('live')
    await pickModel(QWEN)

    await waitFor(() =>
      expect(requestGateway).toHaveBeenCalledWith('config.set', { key: 'reasoning', session_id: 'live', value: 'high' })
    )
    expect(result.current.defaultEffort).toBe('high')
  })
})
