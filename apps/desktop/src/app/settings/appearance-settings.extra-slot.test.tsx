// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { registry } from '@/contrib/registry'
import { $chatTextScale } from '@/store/chat-text-scale'
import { $activeGatewayProfile, normalizeProfileKey } from '@/store/profile'
import { $shellChoice } from '@/store/shell-variant'
import { $tipsEnabled } from '@/store/tips'
import { $toursEnabled } from '@/store/tours'
import { modePref, ThemeProvider } from '@/themes/context'

import { APPEARANCE_AREAS } from './appearance-contrib'
import { AppearanceSettings } from './appearance-settings'
import { SETTING_IDS, settingElementId } from './settings-manifest'

const disposers: Array<() => void> = []
const initialChoice = $shellChoice.get()
const initialScale = $chatTextScale.get()
const initialTips = $tipsEnabled.get()
const initialTours = $toursEnabled.get()
const profile = normalizeProfileKey($activeGatewayProfile.get())
const initialMode = modePref.resolve(profile)

beforeEach(() => {
  $shellChoice.set(true)
  $chatTextScale.set(110)
  $tipsEnabled.set(true)
  $toursEnabled.set(true)
  Object.defineProperty(Element.prototype, 'scrollIntoView', { configurable: true, value: vi.fn() })
})

afterEach(() => {
  cleanup()
  disposers.splice(0).forEach(dispose => dispose())
  $shellChoice.set(initialChoice)
  $chatTextScale.set(initialScale)
  $tipsEnabled.set(initialTips)
  $toursEnabled.set(initialTours)
  modePref.assign(profile, initialMode)
})

function renderPage(subpage?: string, route = '/settings?tab=appearance') {
  return render(
    <MemoryRouter initialEntries={[route]}>
      <QueryClientProvider client={new QueryClient()}>
        <ThemeProvider>
          <AppearanceSettings subpage={subpage} />
        </ThemeProvider>
      </QueryClientProvider>
    </MemoryRouter>
  )
}

describe('AppearanceSettings extra slot', () => {
  it('mounts plugin extras on the top-level page only, not on deep-link subpages', () => {
    act(() => {
      disposers.push(
        registry.register({
          area: APPEARANCE_AREAS.extra,
          id: 'extra-controls',
          render: () => <span>Extra controls</span>,
          source: 'disk'
        })
      )
    })

    const { unmount } = renderPage('pet')

    expect(screen.queryByText('Extra controls')).toBeNull()
    unmount()

    renderPage()

    expect(screen.getByText('Extra controls')).toBeTruthy()
  })
})

describe('Appearance overview', () => {
  it('keeps every Classic text-size preset selected and reachable through one compact control', async () => {
    $shellChoice.set(false)
    const classic = renderPage('typography')

    const classicRow = classic.container.ownerDocument.getElementById(
      settingElementId(SETTING_IDS.appearance.chatTextScale)
    )!

    const presets = within(classicRow).getAllByRole('button').map(button => button.textContent)
    fireEvent.click(within(classicRow).getByRole('button', { name: '175%' }))
    classic.unmount()

    $shellChoice.set(true)
    const redesign = renderPage()

    const row = redesign.container.ownerDocument.getElementById(
      settingElementId(SETTING_IDS.appearance.chatTextScale)
    )!

    const control = within(row).getByRole('combobox', { name: 'Text size' })
    expect(control.textContent).toBe('175%')
    // A single trigger, not six long inline labels, leaves the row room at narrow widths.
    expect(within(row).getAllByRole('combobox')).toHaveLength(1)
    expect(within(row).queryByRole('group')).toBeNull()

    fireEvent.keyDown(control, { key: 'ArrowDown' })
    expect((await screen.findAllByRole('option')).map(option => option.textContent)).toEqual(presets)
    expect(screen.getByRole('option', { name: '175%' }).getAttribute('aria-selected')).toBe('true')
    fireEvent.keyDown(screen.getByRole('option', { name: '175%' }), { key: 'Escape' })

    for (const preset of presets) {
      fireEvent.keyDown(control, { key: 'ArrowDown' })
      fireEvent.click(await screen.findByRole('option', { name: preset! }))
      expect($chatTextScale.get()).toBe(Number(preset!.replace('%', '')))
      expect(control.textContent).toBe(preset)
      expect(localStorage.getItem('hermes.desktop.chat-text-scale.v1')).toBe(
        preset === '110%' ? null : preset!.replace('%', '')
      )
    }
  })

  it('applies Make it yours mode, text sizes and the combined tips preference through existing stores', async () => {
    renderPage('general')

    for (const name of ['Dark', 'Light']) {
      const radio = screen.getByRole('radio', { name }) as HTMLInputElement
      fireEvent.click(radio)
      expect(radio.checked).toBe(true)
      expect(modePref.resolve(profile)).toBe(name.toLowerCase())
    }

    for (const [name, scale] of [
      ['100%', 100],
      ['125%', 125],
      ['110%', 110]
    ] as const) {
      fireEvent.keyDown(screen.getByRole('combobox', { name: 'Text size' }), { key: 'ArrowDown' })
      fireEvent.click(await screen.findByRole('option', { name }))
      expect($chatTextScale.get()).toBe(scale)
    }

    const tips = screen.getByRole('switch', { name: 'Tips & guided tours' })
    fireEvent.click(tips)
    expect($tipsEnabled.get()).toBe(false)
    expect($toursEnabled.get()).toBe(false)
    fireEvent.click(tips)
    expect($tipsEnabled.get()).toBe(true)
    expect($toursEnabled.get()).toBe(true)
  })

  it('keeps advanced controls collapsed until requested and never repeats the overview text size', () => {
    const { container } = renderPage('general')
    const advanced = container.querySelector('details')!
    expect(advanced.open).toBe(false)

    fireEvent.click(advanced.querySelector('summary')!)
    expect(advanced.open).toBe(true)
    // The overview's "Text size" row is the one chat text-size control; Advanced repeats neither
    // it nor either half of the overview's one "Tips & guided tours" switch.
    expect(screen.queryByText('Chat Text Size')).toBeNull()
    expect(screen.queryByRole('switch', { name: 'In-App Tips' })).toBeNull()
    expect(screen.queryByRole('switch', { name: 'Guided Tours' })).toBeNull()
    expect(screen.getAllByRole('switch', { name: 'Tips & guided tours' })).toHaveLength(1)
  })

  it('renders one text-size control in the redesign and keeps the classic percentage row', () => {
    // Redesign: the overview owns a single compact percentage picker.
    const redesign = renderPage()

    const redesignRow = redesign.container.ownerDocument.getElementById(
      settingElementId(SETTING_IDS.appearance.chatTextScale)
    )!

    expect(within(redesignRow).getByRole('combobox', { name: 'Text size' }).textContent).toBe('110%')
    expect(within(redesignRow).queryAllByRole('button')).toHaveLength(0)
    fireEvent.click(redesign.container.querySelector('details summary')!)
    expect(screen.queryByText('Chat Text Size')).toBeNull()
    redesign.unmount()

    // Classic: the same deep-link id lands on ChatTextScaleRow with the full percentage presets.
    $shellChoice.set(false)
    const classic = renderPage('typography')

    const classicRow = classic.container.ownerDocument.getElementById(
      settingElementId(SETTING_IDS.appearance.chatTextScale)
    )!

    const classicOptions = within(classicRow)
      .getAllByRole('button')
      .map(button => button.textContent)

    expect(within(classicRow).getByText('Chat Text Size')).toBeTruthy()
    expect(classicOptions).toEqual(['90%', '100%', '110%', '125%', '150%', '175%'])
  })

  it('lands the tips and tours deep links on the one tips switch', () => {
    const { container } = renderPage('general')
    const byId = (id: string) => container.ownerDocument.getElementById(settingElementId(id))
    const tips = byId(SETTING_IDS.appearance.tips)
    const tours = byId(SETTING_IDS.appearance.tours)

    expect(tips?.textContent).toContain('Tips & guided tours')
    expect(tours?.contains(tips!)).toBe(true)
  })

  it('reveals an advanced general-setting deep link before focusing its original target', async () => {
    const target = SETTING_IDS.appearance.introSplash
    const { container } = renderPage('general', `/settings?tab=appearance&setting=${target}`)

    expect(container.querySelector('details')!.open).toBe(true)
    await waitFor(() => expect(container.ownerDocument.activeElement?.id).toBe(settingElementId(target)))
  })

  it('preserves specialized subpages and the classic general page', () => {
    const { container, unmount } = renderPage('typography')
    expect(container.querySelector('[data-slot="appearance-overview"]')).toBeNull()
    fireEvent.click(screen.getAllByRole('button', { name: '175%' })[1]!)
    expect($chatTextScale.get()).toBe(175)
    unmount()

    $shellChoice.set(false)
    const classic = renderPage('general')
    expect(classic.container.querySelector('[data-slot="appearance-overview"]')).toBeNull()
    expect(screen.getByRole('switch', { name: 'In-App Tips' })).toBeTruthy()
    expect(screen.queryByRole('radio', { name: 'Light' })).toBeNull()
  })
})

describe('Theme search', () => {
  const search = () => screen.queryByPlaceholderText(/VS Code Marketplace/)

  afterEach(() => {
    delete document.documentElement.dataset.hermesDesktopHost
  })

  it('is left out of the redesigned Webapp, which cannot reach the Marketplace', () => {
    document.documentElement.dataset.hermesDesktopHost = 'browser'
    renderPage('theme')

    expect(screen.getByText('Theme')).toBeTruthy()
    expect(search()).toBeNull()
  })

  it('stays in the native app, and in classic on either host', () => {
    const native = renderPage('theme')
    expect(search()).toBeTruthy()
    native.unmount()

    $shellChoice.set(false)
    document.documentElement.dataset.hermesDesktopHost = 'browser'
    renderPage('theme')
    expect(search()).toBeTruthy()
  })
})
