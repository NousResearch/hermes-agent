// @vitest-environment jsdom
vi.mock('@/api/webapp-access', () => ({ requestSessionHandoff: vi.fn() }))

import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import * as api from '@/api/webapp-access'
import { I18nProvider } from '@/i18n'
import { en } from '@/i18n/en'

import { ContinueOnDeviceDialog } from './continue-on-device-dialog'

const h = en.settings.gateway.webAccess.handoff
const requestSessionHandoff = vi.mocked(api.requestSessionHandoff)
const LINK = 'http://192.168.1.50:9120/webapp/continue/abc123'

function renderDialog() {
  return render(
    <I18nProvider>
      <ContinueOnDeviceDialog onOpenChange={() => undefined} open profile="work" sessionId="20261214_101500_ab12cd" />
    </I18nProvider>
  )
}

afterEach(() => {
  cleanup()
  vi.useRealTimers()
  requestSessionHandoff.mockReset()
  window.location.hash = ''
})

describe('ContinueOnDeviceDialog', () => {
  it('shows a QR code and the link for the chat, then offers a new link once it expires', async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true })
    requestSessionHandoff.mockResolvedValue({ available: true, expires_in_seconds: 600, url: LINK })
    renderDialog()

    const qr = await screen.findByAltText(h.qrAlt)
    expect(qr.getAttribute('src')).toMatch(/^data:image\/png;base64,/)
    expect(screen.getByText(LINK)).toBeTruthy()
    expect(screen.getByText(text => [h.expiresIn('10:00'), h.expiresIn('9:59')].includes(text))).toBeTruthy()
    expect(requestSessionHandoff).toHaveBeenCalledWith('20261214_101500_ab12cd', 'work')

    vi.setSystemTime(Date.now() + 601_000)
    await act(() => vi.advanceTimersByTimeAsync(1_000))

    expect(screen.getByText(h.expired)).toBeTruthy()
    expect(screen.queryByAltText(h.qrAlt)).toBeNull()
    fireEvent.click(screen.getByRole('button', { name: h.newLink }))
    await waitFor(() => expect(requestSessionHandoff).toHaveBeenCalledTimes(2))
  })

  it('explains a Webapp only this computer can reach and opens Web access settings', async () => {
    requestSessionHandoff.mockResolvedValue({ available: false, reason: 'local_only' })
    renderDialog()

    await screen.findByText(h.reasons.local_only)
    expect(screen.queryByAltText(h.qrAlt)).toBeNull()
    fireEvent.click(screen.getByRole('button', { name: h.openSettings }))
    expect(window.location.hash).toBe('#/settings?tab=web-access')
  })
})
