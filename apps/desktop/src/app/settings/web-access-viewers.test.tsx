// @vitest-environment jsdom
vi.mock('@/hermes', () => ({
  getWebAccessViewers: vi.fn(),
  revokeWebAccessViewer: vi.fn()
}))

import { QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $apiRequestScope } from '@/api/client'
import type { WebAccessViewer, WebAccessViewers } from '@/api/webapp-access'
import * as hermes from '@/hermes'
import { I18nProvider } from '@/i18n'
import { en } from '@/i18n/en'
import { queryClient } from '@/lib/query-client'
import { $notifications, clearNotifications } from '@/store/notifications'

import { WebAccessViewersList } from './web-access-viewers'

const mocked = vi.mocked(hermes)
const v = en.settings.gateway.webAccess.viewers

function viewer(id: string, device: string, extra: Partial<WebAccessViewer> = {}): WebAccessViewer {
  return {
    created_at: 1_700_000_000,
    device,
    id,
    kind: 'native',
    last_contact: 1_700_000_100,
    open_sockets: 1,
    provider: 'nous',
    revoked: false,
    revoked_at: null,
    scope: 'full access as the signed-in account',
    user: 'owner@example.com',
    ...extra
  }
}

const PHONE = viewer('g-phone', 'Pixel phone', { open_sockets: 2 })
const LAPTOP = viewer('g-laptop', 'Work laptop')

function renderList(answer: WebAccessViewers) {
  mocked.getWebAccessViewers.mockResolvedValue(answer)

  return render(
    <QueryClientProvider client={queryClient}>
      <I18nProvider>
        <WebAccessViewersList v={v} />
      </I18nProvider>
    </QueryClientProvider>
  )
}

beforeEach(() => {
  queryClient.clear()
  clearNotifications()
  vi.clearAllMocks()
})

afterEach(() => {
  cleanup()
  queryClient.clear()
})

describe('WebAccessViewersList', () => {
  it('dismisses a pending sign-out when the target machine changes', async () => {
    const original = $apiRequestScope.get()
    try {
      renderList({ providers: [], viewers: [PHONE] })
      fireEvent.click(await screen.findByRole('button', { name: v.signOut }))
      expect(await screen.findByText(v.confirmTitle('Pixel phone'))).toBeTruthy()
      mocked.getWebAccessViewers.mockResolvedValue({ providers: [], viewers: [LAPTOP] })
      act(() => $apiRequestScope.setKey('connectionId', 'different-host'))
      expect(await screen.findByText('Work laptop')).toBeTruthy()
      expect(screen.queryByRole('dialog')).toBeNull()
      expect(mocked.revokeWebAccessViewer).not.toHaveBeenCalled()
    } finally {
      cleanup()
      $apiRequestScope.set(original)
    }
  })

  it('lists each device with its account, access and open connections, and says which sign-ins cannot be signed out alone', async () => {
    renderList({
      providers: [
        { individual_revocation: true, provider: 'nous', reason: '' },
        { individual_revocation: false, provider: 'session-token', reason: 'shared' }
      ],
      viewers: [PHONE, viewer('g-old', 'Old tablet', { open_sockets: 0, revoked: true, revoked_at: 1_700_000_200 })]
    })

    expect(await screen.findByText('Pixel phone')).toBeTruthy()
    expect(screen.getAllByText(v.account('owner@example.com', 'nous'))).toHaveLength(2)
    expect(screen.getAllByText(v.fullAccess)).toHaveLength(2)
    expect(screen.getByText(content => content.includes(v.openConnections(2)))).toBeTruthy()
    expect(screen.getByText(v.sharedLimit('session-token'))).toBeTruthy()
    // A device already signed out says so and offers no second sign-out.
    expect(screen.getByText(v.signedOut)).toBeTruthy()
    expect(screen.getAllByRole('button', { name: v.signOut })).toHaveLength(1)
  })

  it('signs out only the confirmed device, after confirmation, and re-reads the list', async () => {
    renderList({ providers: [], viewers: [PHONE, LAPTOP] })
    mocked.revokeWebAccessViewer.mockResolvedValue({ closed_sockets: 2, id: 'g-phone', ok: true })

    const [phoneButton] = await screen.findAllByRole('button', { name: v.signOut })
    fireEvent.click(phoneButton)

    // Nothing is revoked until the dialog is confirmed.
    expect(await screen.findByText(v.confirmTitle('Pixel phone'))).toBeTruthy()
    expect(mocked.revokeWebAccessViewer).not.toHaveBeenCalled()

    const dialog = screen.getByRole('dialog')
    const confirm = Array.from(dialog.querySelectorAll('button')).find(button => button.textContent === v.signOut)
    fireEvent.click(confirm!)

    await waitFor(() => expect(mocked.revokeWebAccessViewer).toHaveBeenCalledTimes(1))
    expect(mocked.revokeWebAccessViewer).toHaveBeenCalledWith('g-phone')
    await waitFor(() => expect($notifications.get().some(n => n.message === v.revoked('Pixel phone'))).toBe(true))
    await waitFor(() => expect(mocked.getWebAccessViewers.mock.calls.length).toBeGreaterThan(1))
  })

  it('keeps the dialog open with the reason when the sign-out fails', async () => {
    renderList({ providers: [], viewers: [PHONE] })
    mocked.revokeWebAccessViewer.mockRejectedValue(new Error('No such signed-in device.'))

    fireEvent.click(await screen.findByRole('button', { name: v.signOut }))
    const dialog = await screen.findByRole('dialog')
    const confirm = Array.from(dialog.querySelectorAll('button')).find(button => button.textContent === v.signOut)
    fireEvent.click(confirm!)

    expect(await screen.findByText(v.revokeFailed('No such signed-in device.'))).toBeTruthy()
    expect(screen.getByRole('dialog')).toBeTruthy()
    expect($notifications.get().some(n => n.message === v.revoked('Pixel phone'))).toBe(false)
  })

  it('says when the list cannot be read, and when no device has signed in', async () => {
    mocked.getWebAccessViewers.mockRejectedValueOnce(new Error('403'))
    render(
      <QueryClientProvider client={queryClient}>
        <I18nProvider>
          <WebAccessViewersList v={v} />
        </I18nProvider>
      </QueryClientProvider>
    )
    expect(await screen.findByText(v.failed)).toBeTruthy()
    cleanup()
    queryClient.clear()

    renderList({ providers: [], viewers: [] })
    expect(await screen.findByText(v.empty)).toBeTruthy()
  })
})
