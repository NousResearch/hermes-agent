// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n/context'
import { en } from '@/i18n/en'
import { $gateway } from '@/store/gateway'
import { $sendDiagnostics, requestSendDiagnostics } from '@/store/send-diagnostics'
import { $gatewayState } from '@/store/session'

import { SendDiagnosticsHost } from './send-diagnostics-dialog'

const originalGateway = $gateway.get()
// Both shells' wording ends this way.
const NEEDS_CONNECTION = /upload once Hermes is connected to it/

afterEach(() => {
  cleanup()
  $sendDiagnostics.set(null)
  $gateway.set(originalGateway)
  $gatewayState.set('idle')
})

it('cannot upload while disconnected, and says why; reconnecting enables Upload without sending', async () => {
  const request = vi.fn().mockResolvedValue({ ok: true, upload_id: 'u1' })
  $gateway.set({ request } as never)
  $gatewayState.set('closed')
  requestSendDiagnostics('Turn failed')

  render(
    <I18nProvider configClient={null} initialLocale="en">
      <SendDiagnosticsHost />
    </I18nProvider>
  )

  const upload = () => screen.getByRole<HTMLButtonElement>('button', { name: en.sendDiagnostics.upload })

  expect(upload().disabled).toBe(true)
  expect(screen.getByText(NEEDS_CONNECTION)).toBeTruthy()

  await act(async () => $gatewayState.set('open'))

  expect(upload().disabled).toBe(false)
  expect(screen.queryByText(NEEDS_CONNECTION)).toBeNull()
  expect(request).not.toHaveBeenCalled()

  await act(async () => {
    fireEvent.click(upload())
  })
  expect(request).toHaveBeenCalledOnce()
})
