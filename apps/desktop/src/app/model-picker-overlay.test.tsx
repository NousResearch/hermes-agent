import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import type { WritableAtom } from 'nanostores'
import { afterEach, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'
import { requestModelOptions } from '@/lib/model-options'
import { startManualOnboarding } from '@/store/onboarding'
import { $activeSessionId, $currentModel, $currentProvider, $gatewayState, $modelPickerOpen, $selectedStoredSessionId, setCurrentModelSource } from '@/store/session'
import { $focusedTreePaneId as $focusedTreePaneIdMock } from '@/store/session-focus'
import { $sessionStates, $sessionTiles } from '@/store/session-states'
import { stubMenuDomApis, stubResizeObserver } from '@/test/jsdom'

import { ModelPickerOverlay } from './model-picker-overlay'

// The mock below replaces the computed store with a writable atom.
const $focusedTreePaneId = $focusedTreePaneIdMock as unknown as WritableAtom<null | string>

vi.mock('@/store/session-focus', async () => {
  const { atom, computed } = await import('nanostores')
  const { $selectedStoredSessionId } = await import('@/store/session')
  const TILE_PANE_PREFIX = 'session-tile:'
  const $focusedTreePaneId = atom<null | string>(null)

  // Only the tree focus is driven by the test; the session derivations stay real.
  return {
    $focusedSessionIsTile: computed($focusedTreePaneId, active => Boolean(active?.startsWith(TILE_PANE_PREFIX))),
    $focusedStoredSessionId: computed([$focusedTreePaneId, $selectedStoredSessionId], (active, selected) =>
      active?.startsWith(TILE_PANE_PREFIX) ? active.slice(TILE_PANE_PREFIX.length) : selected
    ),
    $focusedTreePaneId,
    TILE_PANE_PREFIX
  }
})
vi.mock('@/hermes', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  getLocalModelsStatus: vi.fn().mockResolvedValue({ loading: {} })
}))
vi.mock('@/lib/model-options', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  requestModelOptions: vi.fn().mockResolvedValue({ model: '', provider: '', providers: [] })
}))
vi.mock('@/store/onboarding', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  startManualOnboarding: vi.fn()
}))

stubResizeObserver()
stubMenuDomApis()

afterEach(() => {
  cleanup()
  vi.clearAllMocks()
  $activeSessionId.set(null)
  $currentModel.set('')
  $currentProvider.set('')
  setCurrentModelSource('')
  $sessionStates.set({})
  $sessionTiles.set([])
  $focusedTreePaneId.set(null)
  $selectedStoredSessionId.set(null)
  $modelPickerOpen.set(false)
  $gatewayState.set('idle')
})

it('reads the catalog from the backend profile but hands the Desktop alias to provider setup', async () => {
  $gatewayState.set('open')
  $modelPickerOpen.set(true)
  $selectedStoredSessionId.set('primary-a')
  $sessionTiles.set([
    {
      ownerRoute: { connectionId: 'connection-b', profile: 'desktop-b', targetProfile: 'backend-b' },
      storedSessionId: 'tile-b'
    }
  ])
  $focusedTreePaneId.set('session-tile:tile-b')
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })

  render(
    <QueryClientProvider client={client}>
      <I18nProvider>
        <ModelPickerOverlay
          onSelect={() => undefined}
          ownerConnectionId="connection-a"
          profile="default"
          requestGateway={async () => undefined as never}
        />
      </I18nProvider>
    </QueryClientProvider>
  )

  await waitFor(() => expect(requestModelOptions).toHaveBeenCalled())
  expect(vi.mocked(requestModelOptions).mock.calls.every(([options]) => options.profile === 'backend-b')).toBe(true)

  fireEvent.click(await screen.findByRole('button', { name: 'Add provider' }))
  expect(startManualOnboarding).toHaveBeenCalledWith(undefined, { connectionId: 'connection-b', profile: 'desktop-b' })
  client.clear()
})

it('shows Use default in the overlay for drafts and open chats and routes clicks to onFollowDefault', async () => {
  $gatewayState.set('open')
  $modelPickerOpen.set(true)
  $activeSessionId.set(null)
  $currentModel.set('model-beta')
  $currentProvider.set('custom')
  setCurrentModelSource('manual')

  vi.mocked(requestModelOptions).mockResolvedValue({
    default_model: 'model-alpha',
    default_provider: 'custom',
    model: 'model-beta',
    provider: 'custom',
    providers: [{ authenticated: true, models: ['model-alpha', 'model-beta'], name: 'Custom', slug: 'custom' }]
  })

  const onFollowDefault = vi.fn()
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })

  const overlayProps = {
    onFollowDefault,
    onSelect: () => undefined,
    profile: 'default',
    requestGateway: async () => undefined as never
  }

  const first = render(
    <QueryClientProvider client={client}>
      <I18nProvider>
        <ModelPickerOverlay {...overlayProps} />
      </I18nProvider>
    </QueryClientProvider>
  )

  const draftRow = await screen.findByText('Use default (Model Alpha)')
  expect(draftRow.closest('[role="option"]')?.querySelector('.codicon-check')).toBeNull()
  fireEvent.click(draftRow)
  expect(onFollowDefault).toHaveBeenCalledWith(null)
  first.unmount()

  // Open chat following default: Use default row is checked.
  $modelPickerOpen.set(true)
  $activeSessionId.set('runtime-1')
  $sessionStates.set({
    'runtime-1': {
      model: 'model-alpha',
      modelFollowsDefault: true,
      provider: 'custom'
    } as never
  })

  const second = render(
    <QueryClientProvider client={client}>
      <I18nProvider>
        <ModelPickerOverlay {...overlayProps} />
      </I18nProvider>
    </QueryClientProvider>
  )

  const openFollowRow = (await screen.findByText('Use default (Model Alpha)')).closest('[role="option"]')
  expect(openFollowRow?.querySelector('.codicon-check')).not.toBeNull()
  second.unmount()

  // Open pinned chat: clicking Use default resets that session id.
  $modelPickerOpen.set(true)
  $sessionStates.set({
    'runtime-1': {
      model: 'model-beta',
      modelFollowsDefault: false,
      provider: 'custom'
    } as never
  })
  onFollowDefault.mockClear()

  render(
    <QueryClientProvider client={client}>
      <I18nProvider>
        <ModelPickerOverlay {...overlayProps} />
      </I18nProvider>
    </QueryClientProvider>
  )

  fireEvent.click(await screen.findByText('Use default (Model Alpha)'))
  expect(onFollowDefault).toHaveBeenCalledWith('runtime-1')
  client.clear()
})
