import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'

const keepApp = vi.fn(async (input: { title: string }) => ({ source_path: '/x/index.html', title: input.title }))

vi.mock('@/store/kept-apps', () => ({ keepApp: (input: { title: string }) => keepApp(input) }))
vi.mock('@/store/notifications', () => ({ notify: () => {} }))

const { KeepAppDialog } = await import('./keep-app-dialog')

afterEach(() => {
  cleanup()
  keepApp.mockClear()
})

describe('KeepAppDialog', () => {
  it('keeps the app only on submit; Space types into the name and toggles choices', async () => {
    const onClose = vi.fn()

    const { baseElement } = render(
      <I18nProvider configClient={null} initialLocale="en">
        <KeepAppDialog existing={null} html="<p>x</p>" onClose={onClose} open source="s" title="Reading" />
      </I18nProvider>
    )

    const name = screen.getByRole('textbox')
    fireEvent.keyDown(name, { code: 'Space', key: ' ' })
    fireEvent.change(name, { target: { value: 'Reading tracker' } })

    for (const radio of screen.getAllByRole('radio')) {
      fireEvent.keyDown(radio, { code: 'Space', key: ' ' })
    }

    fireEvent.keyDown(screen.getByRole('checkbox'), { code: 'Space', key: ' ' })
    expect(keepApp).not.toHaveBeenCalled()

    fireEvent.click(baseElement.querySelector('[data-slot="keep-app-submit"]')!)
    await waitFor(() => expect(keepApp).toHaveBeenCalledTimes(1))
    expect(keepApp.mock.calls[0]![0]).toMatchObject({ network: false, title: 'Reading tracker' })
    await waitFor(() => expect(onClose).toHaveBeenCalled())
  })

  it('an update starts from the declined internet choice and says what offline does not stop', () => {
    const existing = { network: false, title: 'Reading tracker', upkeep: 'stateful' } as never

    const { baseElement } = render(
      <I18nProvider configClient={null} initialLocale="en">
        <KeepAppDialog existing={existing} html="<p>y</p>" onClose={() => {}} open source="s" title="Reading" />
      </I18nProvider>
    )

    expect(screen.getByRole('checkbox').getAttribute('aria-checked')).toBe('false')
    expect(baseElement.querySelector('[data-slot="keep-app-offline-limit"]')?.textContent).toContain('WebRTC')

    fireEvent.click(screen.getByRole('checkbox'))
    expect(baseElement.querySelector('[data-slot="keep-app-offline-limit"]')).toBeNull()
  })
})
