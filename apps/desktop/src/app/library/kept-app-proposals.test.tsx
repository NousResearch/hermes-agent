import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'

const item = {
  action: 'propose-issue',
  at: 1,
  id: 'p1',
  label: 'Propose issue',
  profile: 'default',
  target: 'Issues',
  value: 'Crash on save'
}
const listKeptAppProposals = vi.fn(async () => [item])
const revokeKeptAppAction = vi.fn(async () => {})

vi.mock('@/store/kept-apps', () => ({
  listKeptAppProposals: () => listKeptAppProposals(),
  revokeKeptAppAction: (...args: unknown[]) => revokeKeptAppAction(...(args as []))
}))
vi.mock('@/store/notifications', () => ({ notifyError: () => {} }))

const { KeptAppProposals } = await import('./kept-app-proposals')

afterEach(() => {
  cleanup()
  revokeKeptAppAction.mockClear()
})

describe('KeptAppProposals', () => {
  it('lists proposed items and revokes a button only after its own confirmation', async () => {
    const onRevoked = vi.fn()
    const owner = { connectionId: 'local', key: 'local:default', profile: 'default' }
    const action = {
      approved_at: 1,
      id: 'propose-issue',
      kind: 'propose_item' as const,
      label: 'Propose issue',
      target: 'Issues'
    }

    const { baseElement } = render(
      <I18nProvider configClient={null} initialLocale="en">
        <KeptAppProposals actions={[action]} appId="a1" onClose={() => {}} onRevoked={onRevoked} open owner={owner} />
      </I18nProvider>
    )

    await waitFor(() =>
      expect(baseElement.querySelector('[data-proposal="p1"]')?.textContent).toContain('Crash on save')
    )

    fireEvent.click(baseElement.querySelector('[data-revoke-action="propose-issue"]')!)
    fireEvent.click(await screen.findByRole('button', { name: 'Cancel' }))
    await waitFor(() => expect(baseElement.querySelector('[data-revoke-action]')).not.toBeNull())
    expect(revokeKeptAppAction).not.toHaveBeenCalled()

    fireEvent.click(baseElement.querySelector('[data-revoke-action="propose-issue"]')!)
    fireEvent.click(await screen.findByRole('button', { name: 'Revoke' }))
    await waitFor(() => expect(onRevoked).toHaveBeenCalledWith('propose-issue'))
    expect(revokeKeptAppAction).toHaveBeenCalledTimes(1)
    expect(revokeKeptAppAction.mock.calls[0]).toEqual([owner, 'a1', 'propose-issue'])
  })
})
