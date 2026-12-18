import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, within } from '@testing-library/react'
import { afterEach, beforeAll, expect, it, vi } from 'vitest'

beforeAll(async () => {
  vi.resetModules()
  localStorage.clear()
  window.document.documentElement.dataset.hermesDesktopHost = 'browser'
  // Host detection must precede module initialization; cold graph loading is setup, not interaction.
  await import('@/app/settings/keybind-settings')
}, 60_000)

afterEach(() => {
  cleanup()
  window.document.body.replaceChildren()
  delete window.document.documentElement.dataset.hermesDesktopHost
})

it('renders the resolved browser binding in the first-run tip, tooltips and settings, including remaps', async () => {
  const { TipBubble } = await import('@/components/tips/tip-bubble')
  const { TipKeybindLabel } = await import('@/components/ui/tooltip')
  const { KeybindSettings } = await import('@/app/settings/keybind-settings')
  const { I18nProvider } = await import('@/i18n')
  const { TIP_CATALOG } = await import('@/lib/tips/catalog')
  const { setBinding } = await import('@/store/keybinds')
  // resetModules must give this preference and the editor the same fresh store.
  const { $shellChoice } = await import('@/store/shell-variant')
  const tip = TIP_CATALOG.find(entry => entry.id === 'new-session')!
  const anchor = window.document.createElement('button')
  window.document.body.append(anchor)
  $shellChoice.set(true)

  // The shortcuts page now carries the send-behaviour panel, which reads config
  // through react-query.
  const view = render(
    <QueryClientProvider client={new QueryClient()}>
      <I18nProvider configClient={null} initialLocale="en">
      <TipBubble anchor={anchor} keybind={tip.keybind} onClose={() => {}} side="right" text="Start a new session" />
      <div data-testid="shortcut-labels">
        <TipKeybindLabel actionId="session.new" />
        <TipKeybindLabel actionId="session.newTab" />
        <TipKeybindLabel actionId="view.closeTab" />
      </div>
      <div data-testid="settings">
        <KeybindSettings subpage="shortcuts" />
      </div>
      </I18nProvider>
    </QueryClientProvider>
  )

  const status = () => view.getByRole('status').textContent
  expect(status()).toContain('Alt')
  expect(within(view.getByRole('status')).getByText('N')).toBeTruthy()
  const labels = within(view.getByTestId('shortcut-labels'))
  const labelText = view.getByTestId('shortcut-labels').textContent

  for (const key of ['N', 'T', 'W']) {
    expect(labelText).toContain(`Alt+${key}`)
  }

  expect(labelText).not.toContain('Ctrl')

  fireEvent.click(view.getByTestId('settings').querySelector('summary')!)
  const search = view.getByRole('textbox', { name: 'Search shortcuts…' })
  fireEvent.change(search, { target: { value: 'session.new' } })
  const row = within(view.getByTestId('settings')).getByText('New chat').parentElement!
  expect(within(row).getByText('Alt')).toBeTruthy()
  expect(within(row).getByText('N')).toBeTruthy()
  expect(within(row).queryByRole('button', { name: 'Reset to default' })).toBeNull()

  act(() => setBinding('session.new', ['mod+shift+f6']))
  expect(within(view.getByRole('status')).getByText('F6')).toBeTruthy()
  expect(labels.getByText(/F6$/)).toBeTruthy()
  expect(within(row).getByText('F6')).toBeTruthy()
  fireEvent.click(within(row).getByRole('button', { name: 'Reset to default' }))
  expect(within(row).getByText('N')).toBeTruthy()

  act(() => setBinding('session.new', []))
  expect(view.getByRole('status').querySelector('kbd')).toBeNull()
  expect(view.getByTestId('shortcut-labels').textContent).not.toContain('Alt+N')
})
