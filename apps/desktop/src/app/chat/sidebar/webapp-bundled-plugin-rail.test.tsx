// @vitest-environment jsdom
import { act, cleanup, render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeAll, expect, it, vi } from 'vitest'

// The machine's shared UI preferences land in this fresh Webapp origin's localStorage BEFORE the
// app's module graph evaluates (`lib/ui-preferences/boot.ts`). Kanban is a BUNDLED plugin, so the
// desktop app's switch is the machine's switch: the rail must render the row it renders (#166985).
vi.hoisted(() => {
  globalThis.localStorage.setItem('hermes.desktop.bundledPluginDecisions.v1', JSON.stringify({ kanban: true }))
})

import { SIDEBAR_NAV_AREA } from '@/app/routes'
import { RootTooltipProvider } from '@/components/ui/tooltip'
import { discoverBundledPlugins } from '@/contrib/plugins'
import { $bundledPluginDecisions, $pluginDecisions, $pluginRecords, setPluginEnabled } from '@/contrib/plugins-store'
import { registry } from '@/contrib/registry'

import { SimplifiedGlobalNav } from './simplified-global-nav'

vi.mock('@/contrib/runtime-loader', () => ({ watchRuntimePlugins: vi.fn() }))
vi.mock('@/plugins/kanban/api', async () => ({
  ...(await vi.importActual('@/plugins/kanban/api')),
  bindApi: () => () => {}
}))

beforeAll(() => {
  discoverBundledPlugins()
})

afterEach(() => {
  cleanup()
  delete globalThis.document.documentElement.dataset.hermesDesktopHost
  // Shuffle-safe (Vitest runs this file's tests in a random order): a test may have flipped the
  // shared switch or recorded a per-origin choice, and the next one starts from the machine's map.
  globalThis.localStorage.removeItem('hermes.desktop.pluginDecisions.v2')
  $pluginDecisions.set({})
  $bundledPluginDecisions.set({ kanban: true })
})

function renderRail() {
  globalThis.document.documentElement.dataset.hermesDesktopHost = 'browser'

  return render(
    <MemoryRouter>
      <RootTooltipProvider>
        <SimplifiedGlobalNav onNavigate={vi.fn()} />
      </RootTooltipProvider>
    </MemoryRouter>
  )
}

it('renders the bundled Kanban row the machine enables in the desktop app (Webapp origin, no local choice)', () => {
  // This browser origin never recorded a choice of its own: the row comes from the shared map.
  expect($pluginDecisions.get().kanban).toBeUndefined()
  expect(registry.getArea(SIDEBAR_NAV_AREA).some(contribution => contribution.id === 'kanban:nav')).toBe(true)

  const { container } = renderRail()

  expect(container.querySelector("[data-slot='rail-divider']")).not.toBeNull()
  const plugins = container.querySelector<HTMLElement>("[data-slot='rail-plugins']")
  expect(plugins).not.toBeNull()
  expect(screen.getByRole('button', { name: 'Kanban' })).toBeTruthy()
})

it('follows the shared switch: turning Kanban off here removes its row and writes the machine map', async () => {
  expect($pluginRecords.get().kanban?.status).toBe('loaded')

  await act(async () => {
    await setPluginEnabled('kanban', false)
  })

  const { container } = renderRail()

  expect($bundledPluginDecisions.get().kanban).toBe(false)
  expect(screen.queryByRole('button', { name: 'Kanban' })).toBeNull()
  expect(container.querySelector("[data-slot='rail-plugins']")).toBeNull()
  expect(container.querySelector("[data-slot='rail-divider']")).toBeNull()

  // Back on, so the row and the machine's answer agree again.
  await act(async () => {
    await setPluginEnabled('kanban', true)
  })
})

it('starts and stops a bundled plugin when another window flips the shared switch after discovery', async () => {
  expect($pluginRecords.get().kanban?.status).toBe('loaded')

  // Desktop's other window writes the machine map; this open Webapp follows live.
  await act(async () => {
    $bundledPluginDecisions.set({ kanban: false })
  })
  expect($pluginRecords.get().kanban?.status).toBe('disabled')
  expect(registry.getArea(SIDEBAR_NAV_AREA).some(contribution => contribution.id === 'kanban:nav')).toBe(false)

  await act(async () => {
    $bundledPluginDecisions.set({ kanban: true })
  })
  expect($pluginRecords.get().kanban?.status).toBe('loaded')
  expect(registry.getArea(SIDEBAR_NAV_AREA).some(contribution => contribution.id === 'kanban:nav')).toBe(true)
})
