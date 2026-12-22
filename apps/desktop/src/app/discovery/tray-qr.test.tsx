import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $trayCleared, $traySeen } from '@/store/notification-tray'
import { $gatewayState } from '@/store/session'

import { discoveryCopy } from './discovery-copy'
import { NotificationBell } from './notification-tray'
import { TrayCard } from './tray-items'
import { MOBILE_APP_DOWNLOAD_URL, safeQrUrl, TrayQrAttachment, TrayQrCode } from './tray-qr'

vi.mock('qrcode', () => ({
  toDataURL: vi.fn(async (url: string) => `data:image/png;base64,QR:${encodeURIComponent(url)}`)
}))

const copy = discoveryCopy('en')

beforeEach(() => {
  window.localStorage.clear()
  $traySeen.set([])
  $trayCleared.set([])
  $gatewayState.set('closed')
})

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
})

describe('notification tray QR code', () => {
  it('accepts only https URLs without credentials', () => {
    expect(safeQrUrl('https://hermesagent.com/mobile/download')).toBe('https://hermesagent.com/mobile/download')
    expect(safeQrUrl('http://hermesagent.com/mobile/download')).toBeNull()
    expect(safeQrUrl('javascript:alert(1)')).toBeNull()
    expect(safeQrUrl('https://user:pass@hermesagent.com/mobile/download')).toBeNull()
  })

  it('attaches the mobile download QR code to the Hermes Mobile tray card without duplicating it', async () => {
    const openExternal = vi.fn()
    vi.stubGlobal('hermesDesktop', { openExternal })
    $gatewayState.set('open')

    render(
      <MemoryRouter>
        <NotificationBell />
      </MemoryRouter>
    )

    const bell = screen.getByRole('button', { name: copy.tray.title })
    fireEvent.click(bell)
    const tray = screen.getByRole('dialog', { name: copy.tray.title })

    // Only one Hermes Mobile surface exists in the tray (no duplicate footer promo).
    expect(within(tray).getAllByText(copy.mobileApp.title)).toHaveLength(1)

    const img = await within(tray).findByRole('img', { name: copy.mobileApp.qrLabel })
    expect(img.getAttribute('src')).toContain(encodeURIComponent(MOBILE_APP_DOWNLOAD_URL))

    // The card's own line carries the scan hint, so the code stands alone on its tile...
    expect(within(tray).getByText(copy.mobileApp.description)).toBeTruthy()
    expect(tray.querySelector('.discovery-tray-card-qr-caption')).toBeNull()

    // ...and the action is the tray's quiet secondary, not the update's loud primary.
    const action = within(tray).getByRole('button', { name: new RegExp(copy.mobileApp.action) })
    expect(action.getAttribute('data-emphasis')).toBe('secondary')

    // Dismissing the card removes both the card and its QR via the tray's unified ledger.
    await act(async () => {
      fireEvent.click(within(tray).getByRole('button', { name: copy.tray.dismissNamed(copy.mobileApp.title) }))
    })
    expect(within(tray).queryByRole('img', { name: copy.mobileApp.qrLabel })).toBeNull()
    expect(within(tray).getByText(copy.tray.empty)).toBeTruthy()
  })

  it('suppresses rendering for non-https URLs across TrayQrCode and TrayQrAttachment', () => {
    const { container } = render(
      <>
        <TrayQrCode label="Bad" url="javascript:alert(1)" />
        <TrayQrAttachment qr={{ label: 'Bad', url: 'http://example.com' }} />
      </>
    )

    expect(container.textContent).toBe('')
    expect(container.querySelector('img')).toBeNull()
  })

  it('renders a reusable inline QR attachment inside any TrayCard when data.qr is provided', async () => {
    render(
      <TrayCard
        data={{
          category: 'mobile',
          headline: 'Connect your phone',
          qr: {
            caption: 'Scan to open on mobile',
            label: 'Mobile QR code',
            url: MOBILE_APP_DOWNLOAD_URL
          },
          summary: 'Use Hermes anywhere'
        }}
        unseen={false}
      />
    )

    await waitFor(() => {
      expect(screen.getByRole('img', { name: 'Mobile QR code' })).toBeTruthy()
    })
    expect(screen.getByText('Scan to open on mobile')).toBeTruthy()
  })
})
