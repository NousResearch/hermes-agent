// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { registry } from '@/contrib/registry'
import type { HermesApiRequest } from '@/global'
import { setApiRequestConnection } from '@/hermes'
import { en } from '@/i18n/en'
import { queryClient } from '@/lib/query-client'
import { $chatTextScale } from '@/store/chat-text-scale'
import { $interfaceMode, setInterfaceMode } from '@/store/interface-mode'
import { $fullModelNames, setFullModelNamesFromConfig } from '@/store/model-name-display'
import { $activeGatewayProfile, normalizeProfileKey } from '@/store/profile'
import { $connection } from '@/store/session'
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

function renderPage(subpage?: string, route = '/settings?tab=appearance', client = new QueryClient()) {
  return render(
    <MemoryRouter initialEntries={[route]}>
      <QueryClientProvider client={client}>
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
  it('shows the Simple / Advanced interface mode control on the overview itself', () => {
    setInterfaceMode('simple')

    try {
      const { container } = renderPage('general')
      const row = container.ownerDocument.getElementById(settingElementId(SETTING_IDS.appearance.interfaceMode))

      expect(row).not.toBeNull()
      const simple = within(row!).getByRole('button', { name: en.interfaceMode.simple.label })
      const advanced = within(row!).getByRole('button', { name: en.interfaceMode.advanced.label })

      expect(simple.getAttribute('aria-pressed')).toBe('true')
      fireEvent.click(advanced)
      expect($interfaceMode.get()).toBe('advanced')
      expect(advanced.getAttribute('aria-pressed')).toBe('true')
    } finally {
      setInterfaceMode('advanced')
    }
  })

  it('renders one interface mode control even with Advanced expanded', () => {
    const { container } = renderPage('general')
    const advanced = container.querySelector('details')!

    fireEvent.click(advanced.querySelector('summary')!)
    expect(advanced.open).toBe(true)

    const controls = container.ownerDocument.querySelectorAll(
      `[id="${settingElementId(SETTING_IDS.appearance.interfaceMode)}"]`
    )

    expect(controls).toHaveLength(1)
  })

  it('keeps the interface mode control on Classic’s window-layout page', () => {
    $shellChoice.set(false)

    const { container } = renderPage('window-layout')

    expect(container.ownerDocument.getElementById(settingElementId(SETTING_IDS.appearance.interfaceMode))).not.toBeNull()
  })

  it('applies Make it yours mode, text sizes and the combined tips preference through existing stores', () => {
    const { container } = renderPage('general')

    for (const name of ['Dark', 'Light']) {
      const radio = screen.getByRole('radio', { name }) as HTMLInputElement
      fireEvent.click(radio)
      expect(radio.checked).toBe(true)
      expect(modePref.resolve(profile)).toBe(name.toLowerCase())
    }
    const textSizeRow = container.ownerDocument.getElementById(
      settingElementId(SETTING_IDS.appearance.chatTextScale)
    )!
    for (const scale of [90, 100, 110, 125, 150, 175] as const) {
      fireEvent.click(within(textSizeRow).getByRole('button', { name: `${scale}%` }))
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
    // Redesign: the single text-size control is the same six Classic percentage presets.
    const redesign = renderPage()
    const redesignRow = redesign.container.ownerDocument.getElementById(
      settingElementId(SETTING_IDS.appearance.chatTextScale)
    )!
    const redesignOptions = within(redesignRow)
      .getAllByRole('button')
      .map(button => button.textContent)
    expect(redesignOptions).toEqual(['90%', '100%', '110%', '125%', '150%', '175%'])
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
    expect(container.querySelector('.global-settings-card')).toBeTruthy()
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

describe('Full Model Names', () => {
  const toggle = () => screen.getByRole<HTMLButtonElement>('switch', { name: 'Full Model Names' })

  function showGateway(connectionId: string) {
    setApiRequestConnection(connectionId)
    $connection.set({ connectionId, mode: 'remote' } as never)
  }

  beforeEach(() => {
    $shellChoice.set(false)
    showGateway('laptop')
  })

  afterEach(() => {
    queryClient.clear()
    setApiRequestConnection(null)
    $connection.set(null)
    setFullModelNamesFromConfig(false)
    vi.unstubAllGlobals()
  })

  it('sends a single field update and waits for it before changing the live labels', async () => {
    const save = Promise.withResolvers<{ ok: boolean }>()

    const api = vi.fn((request: HermesApiRequest) =>
      request.method === 'PUT' ? save.promise : Promise.resolve({ display: { full_model_names: false } })
    )

    vi.stubGlobal('hermesDesktop', { api })
    renderPage('general', undefined, queryClient)
    await waitFor(() => expect(toggle().disabled).toBe(false))

    fireEvent.click(toggle())
    await waitFor(() => expect(toggle().disabled).toBe(true))
    fireEvent.click(toggle())
    const writes = api.mock.calls.map(([request]) => request).filter(request => request.method === 'PUT')
    expect(writes).toEqual([
      {
        path: '/api/config',
        method: 'PUT',
        connectionId: 'laptop',
        profile: 'default',
        body: { config: { display: { full_model_names: true } } }
      }
    ])
    expect($fullModelNames.get()).toBe(false)

    await act(async () => save.resolve({ ok: true }))
    await waitFor(() => expect(toggle().disabled).toBe(false))
    expect(toggle().getAttribute('aria-checked')).toBe('true')
    expect($fullModelNames.get()).toBe(true)
  })

  it('keeps the current gateway setting when a save fails on the previous gateway', async () => {
    const save = Promise.withResolvers<{ ok: boolean }>()

    const api = vi.fn((request: HermesApiRequest) =>
      request.method === 'PUT'
        ? save.promise
        : Promise.resolve({ display: { full_model_names: request.connectionId === 'devbox' } })
    )

    vi.stubGlobal('hermesDesktop', { api })
    renderPage('general', undefined, queryClient)
    await waitFor(() => expect(toggle().disabled).toBe(false))
    fireEvent.click(toggle())
    await waitFor(() => expect(api.mock.calls.some(([request]) => request.method === 'PUT')).toBe(true))

    act(() => {
      showGateway('devbox')
      setFullModelNamesFromConfig(true)
    })
    await waitFor(() => expect(toggle().getAttribute('aria-checked')).toBe('true'))
    expect(toggle().disabled).toBe(false)

    await act(async () => save.reject(new Error('save failed')))
    expect(toggle().getAttribute('aria-checked')).toBe('true')
    expect($fullModelNames.get()).toBe(true)
  })
})

describe('Portal-only dead rows', () => {
  it('omits Vibe Hearts from the Portal chat display and keeps it in classic', () => {
    const portal = renderPage('chat-display')
    expect(within(portal.container).queryByText(/vibe hearts/i)).toBeNull()
    portal.unmount()

    $shellChoice.set(false)
    const classic = renderPage('chat-display')
    expect(within(classic.container).getByText(/vibe hearts/i)).toBeTruthy()
  })

  it('omits App actions from the Portal window & layout page and keeps it in classic', () => {
    const portal = renderPage('window-layout')
    expect(within(portal.container).queryByText(/app actions/i)).toBeNull()
    portal.unmount()

    $shellChoice.set(false)
    const classic = renderPage('window-layout')
    expect(within(classic.container).getByText(/app actions/i)).toBeTruthy()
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

    expect(screen.getAllByText('Theme').length).toBeGreaterThan(0)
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
