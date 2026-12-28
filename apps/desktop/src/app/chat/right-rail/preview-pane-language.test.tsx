// @vitest-environment jsdom
import { act, cleanup, render } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import { I18nProvider, useI18n } from '@/i18n'

import { PreviewPane } from './preview-pane'

afterEach(cleanup)

// Rebuilding the guest, or steering it back to its first address, drops the
// page and what was typed into it (#176355).
it('keeps the open page when the app language changes', async () => {
  let i18n!: ReturnType<typeof useI18n>

  function Page() {
    i18n = useI18n()

    return (
      <PreviewPane
        target={{ kind: 'url', label: 'Preview', source: 'http://localhost:8501', url: 'http://localhost:8501' }}
      />
    )
  }

  const { container } = render(
    <I18nProvider configClient={null} initialLocale="en">
      <Page />
    </I18nProvider>
  )

  const page = container.querySelector('webview')!
  const loadURL = vi.fn(async () => undefined)
  const english = i18n.t.preview.web

  // The user moved on from the address the tab was opened with.
  Object.assign(page, { loadURL })
  act(() => void page.dispatchEvent(Object.assign(new Event('did-navigate'), { url: 'https://example.com/form' })))

  await act(async () => i18n.setLocale('de'))
  await vi.waitFor(() => expect(i18n.t.preview.web).not.toBe(english), { timeout: 10_000 })

  expect(container.querySelector('webview')).toBe(page)
  expect(loadURL).not.toHaveBeenCalled()
})
