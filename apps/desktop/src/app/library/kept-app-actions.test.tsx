import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { atom } from 'nanostores'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'

const ownerKey = atom('local::default')
const exportSnapshot = vi.fn()
const notifyError = vi.fn()

vi.mock('@/store/kept-apps', () => ({
  $focusedKeptAppsOwnerKey: ownerKey,
  approveKeptAppAction: vi.fn(),
  exportKeptAppSnapshot: (...args: unknown[]) => exportSnapshot(...args),
  listKeptAppProposals: vi.fn(async () => []),
  newActionRequestId: () => 'run-1',
  revokeKeptAppAction: vi.fn(),
  runKeptAppAction: vi.fn()
}))
vi.mock('@/store/notifications', () => ({ notify: vi.fn(), notifyError: (...args: unknown[]) => notifyError(...args) }))

const { KeptAppActions } = await import('./kept-app-actions')

const owner = { connectionId: 'local', key: 'local::default', profile: 'default' }

const snapshot = {
  html: '<p>x</p>',
  panels: [{ identity: 'default', keys: ['bugs'], panel: 'entries', source: 'Bug tracker', taken_at: 0 }]
}

function mount(beforeSnapshot: () => Promise<void>) {
  return render(
    <I18nProvider configClient={null} initialLocale="en">
      <KeptAppActions
        actions={[]}
        appId="a1"
        appTitle="Bug tracker"
        beforeSnapshot={beforeSnapshot}
        onApproved={() => {}}
        onRevoked={() => {}}
        owner={owner}
      />
    </I18nProvider>
  )
}

afterEach(() => {
  cleanup()
  exportSnapshot.mockReset()
  notifyError.mockReset()
  ownerKey.set('local::default')
})

describe('KeptAppActions snapshot', () => {
  it('reads the snapshot only after the pending saves settle', async () => {
    let saved!: () => void
    exportSnapshot.mockResolvedValue(snapshot)
    const { baseElement } = mount(() => new Promise<void>(resolve => (saved = resolve)))

    fireEvent.click(baseElement.querySelector('[data-slot="kept-app-snapshot"]')!)
    await act(async () => {})
    expect(exportSnapshot).not.toHaveBeenCalled()

    await act(async () => saved())
    await waitFor(() => expect(exportSnapshot).toHaveBeenCalledWith(owner, 'a1'))
    expect(await screen.findByText(/Bug tracker · from agent default/)).toBeTruthy()
  })

  it('a save that failed shows an error and takes no snapshot; a late result for another agent is dropped', async () => {
    const { baseElement } = mount(() => Promise.reject(new Error('disk full')))
    const button = baseElement.querySelector('[data-slot="kept-app-snapshot"]')!

    fireEvent.click(button)
    await waitFor(() => expect(notifyError).toHaveBeenCalledTimes(1))
    expect(notifyError.mock.calls[0]![1]).toBe('Snapshot not taken: your latest change could not be saved')
    expect(exportSnapshot).not.toHaveBeenCalled()

    cleanup()
    let answer!: (value: typeof snapshot) => void
    exportSnapshot.mockReturnValue(new Promise(resolve => (answer = resolve)))
    const again = mount(async () => {})
    fireEvent.click(again.baseElement.querySelector('[data-slot="kept-app-snapshot"]')!)
    await waitFor(() => expect(exportSnapshot).toHaveBeenCalled())
    act(() => ownerKey.set('local::other'))
    await act(async () => answer(snapshot))
    expect(again.baseElement.querySelector('[data-slot="kept-app-snapshot-panel"]')).toBeNull()
  })
})
