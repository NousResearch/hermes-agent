import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import { MemoryRouter, useLocation } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { RootTooltipProvider } from '@/components/ui/tooltip'
import { createPluginContext } from '@/contrib/plugin'
import { en } from '@/i18n/en'
import { $profiles } from '@/store/profile'
import { $shellChoice } from '@/store/shell-variant'

import { SettingsView } from './index'

const disposers: Array<() => void> = []
const originalDesktop = window.hermesDesktop

beforeEach(() => {
  $profiles.set([])
  window.hermesDesktop = {
    ...originalDesktop,
    api: vi.fn(async () => ({ ok: false, status: 503, error: 'offline' }))
  } as typeof window.hermesDesktop
})

afterEach(() => {
  cleanup()
  $shellChoice.set(null)
  $profiles.set([])
  disposers.splice(0).forEach(dispose => dispose())
  window.hermesDesktop = originalDesktop
})

function LocationProbe() {
  const { pathname, search } = useLocation()

  return <output data-testid="settings-search">{`${pathname}${search}`}</output>
}

function renderSettings(initialEntry: string) {
  return render(
    <MemoryRouter initialEntries={[initialEntry]}>
      <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
        <RootTooltipProvider>
          <SettingsView onClose={vi.fn()} />
          <LocationProbe />
        </RootTooltipProvider>
      </QueryClientProvider>
    </MemoryRouter>
  )
}

describe('Settings breadcrumb clickability (HADESK-395)', () => {
  it.each([
    ['config:chat', 'behavior', 'attachments', en.settings.sections.chat, en.settings.subpages.chatAttachments],
    ['config:workspace', 'projects', 'shell', en.settings.sections.workspace, en.settings.subpages.workspaceShell],
    ['config:browser', 'profile', 'network', 'Browser', en.settings.subpages.browserNetwork],
    ['vault', 'credentials', 'sources', en.settings.nav.vault, en.settings.subpages.vaultSources],
    ['config:memory', 'persistent', 'context', en.settings.sections.memory, en.settings.subpages.memoryContext],
    ['config:voice', 'conversation', 'speech', en.settings.sections.voice, en.settings.subpages.voiceSpeech]
  ])(
    'keeps every parent breadcrumb clickable on %s landing (%s) and deeper subpage (%s) in Portal',
    (tab, landingPage, childPage, groupLabel, childLabel) => {
      $shellChoice.set(true)
      const { unmount } = renderSettings(`/settings?tab=${tab}&page=${landingPage}`)

      // Landing subpage collapses to `Settings › <Group>` so there is no dead non-clickable middle crumb.
      const landingBreadcrumb = screen.getByRole('navigation', { name: en.commandCenter.settings })
      expect(within(landingBreadcrumb).getByRole('button', { name: en.commandCenter.settings })).toBeTruthy()
      expect(landingBreadcrumb.querySelectorAll('span.portal-page-breadcrumb-current')).toHaveLength(1)
      expect(landingBreadcrumb.querySelector('[aria-current="page"]')?.textContent).toBe(groupLabel)
      unmount()

      // Deeper subpage shows `Settings › <Group> › <Subpage>` with BOTH parent crumbs clickable.
      renderSettings(`/settings?tab=${tab}&page=${childPage}`)
      const subBreadcrumb = screen.getByRole('navigation', { name: en.commandCenter.settings })
      expect(within(subBreadcrumb).getByRole('button', { name: en.commandCenter.settings })).toBeTruthy()
      fireEvent.click(within(subBreadcrumb).getByRole('button', { name: groupLabel }))

      const encodedTab = encodeURIComponent(tab)
      expect(screen.getByTestId('settings-search').textContent).toBe(`/settings?tab=${encodedTab}&page=${landingPage}`)
      expect(subBreadcrumb.querySelector('[aria-current="page"]')?.textContent).not.toBe(childLabel)
    }
  )

  it('keeps the middle crumb clickable on non-default Portal subpages and navigates back to the group landing', () => {
    $shellChoice.set(true)
    renderSettings('/settings?tab=config:model&page=delegation')

    const breadcrumb = screen.getByRole('navigation', { name: en.commandCenter.settings })
    const modelCrumb = within(breadcrumb).getByRole('button', { name: 'Models' })
    fireEvent.click(modelCrumb)

    expect(screen.getByTestId('settings-search').textContent).toBe('/settings?tab=config%3Amodel&page=main')
    const afterBreadcrumb = screen.getByRole('navigation', { name: en.commandCenter.settings })
    expect(within(afterBreadcrumb).queryByRole('button', { name: 'Models' })).toBeNull()
    expect(afterBreadcrumb.querySelector('[aria-current="page"]')?.textContent).toBe('Models')
  })
  it('keeps single-page and landing-page parent crumbs clickable on deep-linked subpages in Portal', () => {
    $shellChoice.set(true)
    const { unmount } = renderSettings('/settings?tab=config:appearance&page=theme')

    const appearanceBreadcrumb = screen.getByRole('navigation', { name: en.commandCenter.settings })
    fireEvent.click(within(appearanceBreadcrumb).getByRole('button', { name: en.settings.sections.appearance }))
    expect(screen.getByTestId('settings-search').textContent).toBe('/settings?tab=config%3Aappearance&page=general')
    const appearanceLanding = screen.getByRole('navigation', { name: en.commandCenter.settings })
    expect(within(appearanceLanding).getByText(en.settings.sections.appearance)).toBeTruthy()
    unmount()

    renderSettings('/settings?tab=notifications&page=sounds')
    const notifBreadcrumb = screen.getByRole('navigation', { name: en.commandCenter.settings })
    fireEvent.click(within(notifBreadcrumb).getByRole('button', { name: en.settings.nav.notifications }))
    expect(screen.getByTestId('settings-search').textContent).toBe('/settings?tab=notifications&page=alerts')
    const notificationsLanding = screen.getByRole('navigation', { name: en.commandCenter.settings })
    expect(within(notificationsLanding).getByText(en.settings.nav.notifications)).toBeTruthy()
  })

  it('draws the Settings › Advanced trail on Settings → Advanced tabs in Portal', () => {
    $shellChoice.set(true)
    for (const page of ['desktop', 'runtime']) {
      const { unmount } = renderSettings(`/settings?tab=config:advanced&page=${page}`)
      expect(screen.getByRole('heading', { level: 1, name: en.settings.sections.advanced })).toBeTruthy()
      const breadcrumb = screen.getByRole('navigation', { name: en.commandCenter.settings })
      expect(within(breadcrumb).getByText(en.settings.sections.advanced)).toBeTruthy()
      unmount()
    }
  })

  it('returns to the Settings home from a detail page breadcrumb', () => {
    $shellChoice.set(true)
    renderSettings('/settings?tab=config:advanced&page=runtime')

    const breadcrumb = screen.getByRole('navigation', { name: en.commandCenter.settings })
    fireEvent.click(within(breadcrumb).getByRole('button', { name: en.commandCenter.settings }))

    expect(screen.getByTestId('settings-search').textContent).toBe('/settings')
  })

  it('returns to the Settings home from a top-level destination breadcrumb', () => {
    $shellChoice.set(true)
    renderSettings('/settings?tab=config:appearance')

    const breadcrumb = screen.getByRole('navigation', { name: en.commandCenter.settings })
    fireEvent.click(within(breadcrumb).getByRole('button', { name: en.commandCenter.settings }))

    expect(screen.getByTestId('settings-search').textContent).toBe('/settings')
  })

  it('keeps Plugins clickable on both its first child and nested subpage because Plugins has an overview', () => {
    const ctx = createPluginContext('weather', dispose => disposers.push(dispose))
    ctx.registerSettingsPage({
      children: [{ id: 'units', render: () => <p>Units content</p>, title: 'Units' }],
      id: 'main',
      render: () => <p>Weather home</p>,
      title: 'Weather'
    })

    for (const portal of [true, false]) {
      $shellChoice.set(portal)
      const navName = portal ? en.commandCenter.settings : en.settings.nav.plugins

      const { unmount } = renderSettings('/settings?tab=plugins&plugin=weather:main&ppage=units')
      const subBreadcrumb = screen.getByRole('navigation', { name: navName })
      expect(within(subBreadcrumb).getByRole('button', { name: en.settings.nav.plugins })).toBeTruthy()
      fireEvent.click(within(subBreadcrumb).getByRole('button', { name: 'Weather' }))
      expect(screen.getByTestId('settings-search').textContent).toBe('/settings?tab=plugins&plugin=weather%3Amain')

      const entryBreadcrumb = screen.getByRole('navigation', { name: navName })
      fireEvent.click(within(entryBreadcrumb).getByRole('button', { name: en.settings.nav.plugins }))
      expect(screen.getByTestId('settings-search').textContent).toBe('/settings?tab=plugins')
      unmount()
    }
  })

  it('renders Classic default-subpage middle crumbs as plain text and keeps non-default crumbs clickable', () => {
    $shellChoice.set(false)
    renderSettings('/settings?tab=config:advanced&page=runtime')

    const runtimeBreadcrumb = screen.getByRole('navigation', { name: en.settings.sections.advanced })
    fireEvent.click(within(runtimeBreadcrumb).getByRole('button', { name: en.settings.sections.advanced }))

    expect(screen.getByTestId('settings-search').textContent).toBe('/settings?tab=config%3Aadvanced&page=desktop')
    const desktopBreadcrumb = screen.getByRole('navigation', { name: en.settings.sections.advanced })
    expect(within(desktopBreadcrumb).queryByRole('button', { name: en.settings.sections.advanced })).toBeNull()
    expect(within(desktopBreadcrumb).getByText(en.settings.sections.advanced).tagName).toBe('SPAN')
    expect(desktopBreadcrumb.querySelector('[aria-current="page"]')?.textContent).toBe(
      en.settings.subpages.advancedDesktop
    )
  })
})
