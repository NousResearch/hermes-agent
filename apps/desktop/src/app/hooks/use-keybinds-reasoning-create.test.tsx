import { act, cleanup, renderHook } from '@testing-library/react'
import type { ReactNode } from 'react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

vi.mock('@/themes/context', () => ({
  useTheme: () => ({ resolvedMode: 'light', setMode: vi.fn() })
}))

vi.mock('@/store/profile', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  ensureGatewayAgent: vi.fn().mockResolvedValue(undefined),
  ensureGatewayProfile: vi.fn().mockResolvedValue(undefined)
}))

beforeEach(() => {
  vi.resetModules()
  localStorage.clear()
  vi.spyOn(navigator, 'platform', 'get').mockReturnValue('Linux x86_64')
})

afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
})

// Mount the real keybind layer with a chord on reasoning-up (it ships unbound)
// and return a presser for it.
async function mountReasoningUp() {
  const { setBinding } = await import('@/store/keybinds')
  const { useKeybinds } = await import('./use-keybinds')

  setBinding('composer.reasoningUp', ['alt+.'])

  renderHook(
    () =>
      useKeybinds({
        archiveSelectedSession: vi.fn(),
        openNewSessionTab: vi.fn(),
        requestGateway: vi.fn(),
        startFreshSession: vi.fn(),
        toggleCommandCenter: vi.fn(),
        toggleSelectedPin: vi.fn()
      }),
    { wrapper: ({ children }: { children: ReactNode }) => <MemoryRouter>{children}</MemoryRouter> }
  )

  return () =>
    act(() => {
      window.document.body.dispatchEvent(
        new KeyboardEvent('keydown', { altKey: true, bubbles: true, cancelable: true, code: 'Period', key: '.' })
      )
    })
}

async function createParams() {
  const { desktopSessionCreateParams } = await import(
    '@/app/session/hooks/use-session-actions/session-create-request'
  )

  return desktopSessionCreateParams('', null)
}

// #134677: the composer holds a default-sourced pair that does not describe the
// profile default (gpt-6.1-sol is configured on openai-codex; a stale `nous` sits
// beside it). An effort-only keybind must not promote that pair into a
// session.create override, or the new chat is billed/authenticated via Nous.
it('an effort-only keybind does not make session.create ship model/provider', async () => {
  const pressReasoningUp = await mountReasoningUp()
  const { $currentReasoningEffort, setCurrentModel, setCurrentModelSource, setCurrentProvider, setCurrentReasoningEffort } =
    await import('@/store/session')

  setCurrentModel('gpt-6.1-sol')
  setCurrentProvider('nous')
  setCurrentModelSource('default')
  setCurrentReasoningEffort('low')

  pressReasoningUp()

  expect($currentReasoningEffort.get()).toBe('medium')

  const params = await createParams()

  expect(params).not.toHaveProperty('model')
  expect(params).not.toHaveProperty('provider')
  expect(params).toMatchObject({ reasoning_effort: 'medium' })
})

// Control: a real picker pick ships model + provider together, and a later
// effort keybind does not drop it.
it('a picker pick still ships its model/provider pair after an effort keybind', async () => {
  const pressReasoningUp = await mountReasoningUp()
  const { markComposerSelectionManual, setCurrentModel, setCurrentProvider, setCurrentReasoningEffort } =
    await import('@/store/session')

  setCurrentModel('gpt-6.1-sol')
  setCurrentProvider('openai-codex')
  markComposerSelectionManual()
  setCurrentReasoningEffort('low')

  pressReasoningUp()

  expect(await createParams()).toMatchObject({
    model: 'gpt-6.1-sol',
    provider: 'openai-codex',
    reasoning_effort: 'medium'
  })
})
