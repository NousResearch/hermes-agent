/**
 * A route tile opened BEFORE its plugin route registers must pick up the
 * contribution's title once registration lands. `paneMirror` recomputes titles
 * only when one of its atoms changes; without a routes-area signal the tab
 * kept the humanized-path fallback forever while the pane content healed.
 */
import { act, cleanup, render } from '@testing-library/react'
import type { ReactNode } from 'react'
import { afterEach, beforeAll, expect, it } from 'vitest'

import { paneChrome } from '@/components/pane-shell/tree/renderer/track-model'
import { registry } from '@/contrib/registry'
import { resolveTranslations, setRuntimeI18nLocale } from '@/i18n'
import { I18nProvider } from '@/i18n/context'
import { registerAppLocale } from '@/i18n/registry'
import { $routeTiles, closeRouteTile, openRouteTile } from '@/store/route-tiles'
import { $shellChoice } from '@/store/shell-variant'
import { registerLegacyLocale } from '@/test/legacy-locales'

import { connectionsCopy } from '../capabilities/connectors/redesign/connections-copy'
import { ARTIFACTS_ROUTE, CONNECTIONS_ROUTE } from '../routes'

import { watchRouteTiles } from './route-tile'

const pane = (path: string) => registry.getArea('panes').find(c => c.id === `route-tile:${path}`)
const paneTitle = (path: string) => pane(path)?.title
const chrome = (path: string) => paneChrome(pane(path))

beforeAll(() => {
  watchRouteTiles()
})

const disposers: (() => void)[] = []

afterEach(() => {
  cleanup()
  disposers.splice(0).forEach(dispose => dispose())

  for (const tile of $routeTiles.get()) {
    closeRouteTile(tile.path)
  }

  $shellChoice.set(null)
  setRuntimeI18nLocale('en')
})

it('refreshes the tile title when its route registers after the tile opened', () => {
  openRouteTile('/late-atlas')
  expect(paneTitle('/late-atlas')).toBe('Late Atlas')

  const dispose = registry.register({
    area: 'routes',
    id: 'late-atlas:page',
    title: 'Atlas of Everything',
    data: { path: '/late-atlas' },
    render: () => null
  })

  expect(paneTitle('/late-atlas')).toBe('Atlas of Everything')
  dispose()
})

it('names a built-in page as classic always has, and as the redesign nav does in the live language', () => {
  disposers.push(registerLegacyLocale('de'), registerLegacyLocale('fr'))
  $shellChoice.set(false)
  openRouteTile(ARTIFACTS_ROUTE)

  const tab = (node: ReactNode) =>
    render(
      <I18nProvider configClient={null} initialLocale="de">
        {node}
      </I18nProvider>
    ).container

  const label = tab(chrome(ARTIFACTS_ROUTE).tabTitle?.())
  expect(paneTitle(ARTIFACTS_ROUTE)).toBe('Artifacts')
  expect(chrome(ARTIFACTS_ROUTE).tabTitleText?.()).toBe('Artifacts')
  expect(label.textContent).toBe('Artifacts')

  act(() => $shellChoice.set(true))
  const library = resolveTranslations('de', 'redesign').sidebar.nav.artifacts
  expect(library).not.toBe('Artifacts')
  expect(label.textContent).toBe(library)
  expect(chrome(ARTIFACTS_ROUTE).tabTitleText?.()).toBe(library)

  act(() => setRuntimeI18nLocale('fr'))
  expect(chrome(ARTIFACTS_ROUTE).tabTitleText?.()).toBe(resolveTranslations('fr', 'redesign').sidebar.nav.artifacts)
})

it('names the Connections tile from the surface’s own localized title', () => {
  openRouteTile(CONNECTIONS_ROUTE)
  expect(paneTitle(CONNECTIONS_ROUTE)).toBe('Connections')

  act(() => $shellChoice.set(true))
  expect(chrome(CONNECTIONS_ROUTE).tabTitleText?.()).toBe(connectionsCopy('en').page.title)

  // A German pack's `redesign.connections` string names the tile once German is live.
  disposers.push(registerAppLocale('de', { translations: { 'redesign.connections.page.title': 'Verbindungen' } }))
  act(() => setRuntimeI18nLocale('de'))
  expect(connectionsCopy('de').page.title).toBe('Verbindungen')
  expect(chrome(CONNECTIONS_ROUTE).tabTitleText?.()).toBe('Verbindungen')
})
