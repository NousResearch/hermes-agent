import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import { SendDiagnosticsHost } from '@/components/send-diagnostics-dialog'
import { I18nProvider } from '@/i18n/context'
import { en } from '@/i18n/en'
import { $sendDiagnostics } from '@/store/send-diagnostics'
import {
  $backendUpdateApply,
  $updateApply,
  $updateOverlayOpen,
  $updateOverlayTarget,
  resetUpdateApplyState
} from '@/store/updates'

import { UpdatesOverlay } from './updates-overlay'

const requestGatewayForAgent = vi.hoisted(() => vi.fn())

vi.mock('@/store/gateway', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  requestGatewayForAgent
}))

afterEach((): void => {
  cleanup()
  $updateOverlayOpen.set(false)
  resetUpdateApplyState()
  $sendDiagnostics.set(null)
  requestGatewayForAgent.mockReset()
  vi.restoreAllMocks()
})

it('a failed backend update shares its output from the backend and shows the link in the error box', async () => {
  requestGatewayForAgent.mockResolvedValue({ ok: true, upload_id: 'u1', view_url: 'https://nas.example/view/u1' })
  $updateOverlayTarget.set('backend')
  $updateOverlayOpen.set(true)
  $backendUpdateApply.set({
    applying: false,
    command: null,
    error: 'apply-failed',
    log: [
      { at: 1, message: 'Pulling origin/main', stage: 'pull' },
      { at: 2, message: 'error: venv rebuild failed (exit 3)', stage: 'pull' }
    ],
    message: 'Backend update failed.',
    percent: null,
    stage: 'error'
  })

  await act(async () => {
    render(
      <I18nProvider configClient={null} initialLocale="en">
        <UpdatesOverlay />
        <SendDiagnosticsHost />
      </I18nProvider>
    )
  })

  // The updater output is readable in the box itself.
  expect(screen.getByText(/venv rebuild failed \(exit 3\)/)).toBeTruthy()

  fireEvent.click(screen.getByRole('button', { name: en.errors.sendDiagnostics }))
  // Consent is still explicit and per-upload, inline — not a second modal.
  expect(requestGatewayForAgent).not.toHaveBeenCalled()
  expect(screen.queryByText(en.sendDiagnostics.title)).toBeNull()

  await act(async () => {
    fireEvent.click(screen.getByRole('button', { name: en.sendDiagnostics.upload }))
  })

  const [, , method, params] = requestGatewayForAgent.mock.calls[0]
  expect(method).toBe('diagnostics.share_nous')
  expect(params.error_context).toContain('Backend update failed.')
  expect(params.extra_files['update-output.log']).toContain('venv rebuild failed (exit 3)')
  expect(screen.getByText('https://nas.example/view/u1')).toBeTruthy()
  expect(screen.getByText(en.updates.errorTitle)).toBeTruthy()
})

it('a report never outlives its failure: switching the update target drops it', async () => {
  $updateOverlayTarget.set('backend')
  $updateOverlayOpen.set(true)

  const failed = {
    applying: false,
    command: null,
    error: 'apply-failed',
    log: [{ at: 1, message: 'error: venv rebuild failed (exit 3)', stage: 'pull' as const }],
    message: 'Backend update failed.',
    percent: null,
    stage: 'error' as const
  }

  $backendUpdateApply.set(failed)
  $updateApply.set({ ...failed, message: 'Desktop update failed.' })

  await act(async () => {
    render(
      <I18nProvider configClient={null} initialLocale="en">
        <UpdatesOverlay />
      </I18nProvider>
    )
  })

  fireEvent.click(screen.getByRole('button', { name: en.errors.sendDiagnostics }))
  expect($sendDiagnostics.get()?.errorContext).toContain('Backend update failed.')

  await act(async () => $updateOverlayTarget.set('client'))

  expect($sendDiagnostics.get()).toBeNull()
  expect(screen.queryByRole('button', { name: en.sendDiagnostics.upload })).toBeNull()
  expect(screen.getByRole('button', { name: en.errors.sendDiagnostics })).toBeTruthy()
})
