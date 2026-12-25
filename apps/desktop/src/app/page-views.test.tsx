import { act, cleanup, render, screen } from '@testing-library/react'
import { Suspense } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $shellChoice } from '@/store/shell-variant'

import {
  ArtifactsView,
  CapabilitiesView,
  ConnectionsView,
  CronView,
  preloadRailPage,
  preloadRailPagesInRedesign,
  preloadRailPagesWhenIdle,
  ProfilesView,
  SettingsView
} from './page-views'

const nested = vi.hoisted(() => ({
  directory: vi.fn(async () => undefined),
  agentSettings: vi.fn(async () => undefined),
  agentOverview: vi.fn(async () => undefined),
  capabilities: vi.fn(async () => undefined),
  artifacts: vi.fn(async () => undefined),
  routineDeletes: vi.fn(async () => undefined)
}))

const win = vi.hoisted(() => ({ hud: false }))

vi.mock('@/store/windows', async importOriginal => ({
  ...((await importOriginal()) as Record<string, unknown>),
  isHudWindow: () => win.hud
}))

const page = (name: string) => () => <h1>{name}</h1>

vi.mock('./capabilities', () => ({
  CapabilitiesView: page('Capabilities'),
  ConnectionsView: page('Connections')
}))
vi.mock('./artifacts', () => ({ ArtifactsView: page('Library') }))
vi.mock('./cron', () => ({ CronView: page('Schedules') }))
vi.mock('./messaging', () => ({ MessagingView: page('Messaging') }))
vi.mock('./profiles', () => ({ ProfilesView: page('Agents'), preloadAgentDirectory: nested.directory }))
vi.mock('./agent-settings/entry', () => ({
  SettingsView: page('Settings'),
  preloadAgentSettingsView: nested.agentSettings
}))

vi.mock('./agent-settings/overview-queries', () => ({ prefetchLandingAgentOverview: nested.agentOverview }))
vi.mock('./capabilities/prefetch', () => ({ prefetchCapabilitiesInventory: nested.capabilities }))
vi.mock('./routines/routine-held-delete', () => ({ commitAbandonedRoutineDeletes: nested.routineDeletes }))
vi.mock('@/store/item-index', () => ({ refreshItemIndex: nested.artifacts }))

const idle = new Map<number, () => void>()
let nextId = 0

beforeEach(() => {
  vi.clearAllMocks()
  idle.clear()
  vi.stubGlobal('requestIdleCallback', (task: () => void) => (idle.set(++nextId, task), nextId))
  vi.stubGlobal('cancelIdleCallback', (id: number) => idle.delete(id))
})

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
  $shellChoice.set(null)
})

async function drainIdle() {
  for (let pass = 0; pass < 40; pass += 1) {
    if (idle.size === 0) {
      await act(async () => {
        await vi.dynamicImportSettled()
      })

      if (idle.size === 0) {
        return
      }
    }

    const batch = [...idle.entries()]
    idle.clear()

    for (const [, task] of batch) {
      await act(async () => {
        task()
        await vi.dynamicImportSettled()
      })
    }
  }

  throw new Error('drainIdle did not settle within 40 passes')
}

describe('rail page preloading', () => {
  it('warms every rail destination while idle, so a click paints the page without suspending', async () => {
    preloadRailPagesWhenIdle()
    await drainIdle()

    for (const [View, title] of [
      [ProfilesView, 'Agents'],
      [ConnectionsView, 'Connections'],
      [CapabilitiesView, 'Capabilities'],
      [ArtifactsView, 'Library'],
      [CronView, 'Schedules'],
      [SettingsView, 'Settings']
    ] as const) {
      // Synchronous render, no act: what a rail click commits in its own frame.
      render(
        <Suspense fallback={<p>fallback</p>}>
          <View onClose={() => undefined} />
        </Suspense>
      )

      expect(screen.getByRole('heading', { name: title })).toBeTruthy()
      expect(screen.queryByText('fallback')).toBeNull()
      cleanup()
    }

    // The Agents page's nested chunks are warmed too, not just its entry.
    expect(nested.directory).toHaveBeenCalled()
    expect(nested.agentSettings).toHaveBeenCalled()
    // And the data those pages lay out from, so they paint final rows instead of placeholders.
    expect(nested.agentOverview).toHaveBeenCalled()
    expect(nested.capabilities).toHaveBeenCalled()
    // Library's chunk is warm, but its item index reads chat transcripts: that waits for Library.
    expect(nested.artifacts).not.toHaveBeenCalled()
  })

  it('warms Library on rail hover or focus without reading its item index', async () => {
    preloadRailPage('artifacts')
    await act(async () => {
      await vi.dynamicImportSettled()
    })

    render(
      <Suspense fallback={<p>fallback</p>}>
        <ArtifactsView />
      </Suspense>
    )

    expect(screen.getByRole('heading', { name: 'Library' })).toBeTruthy()
    expect(nested.artifacts).not.toHaveBeenCalled()
  })

  // Classic has no rail: like main, it loads a page and its reads only when the page opens.
  it('warms nothing at launch in classic, and starts once the window flips to the redesign', async () => {
    $shellChoice.set(false)
    const stop = preloadRailPagesInRedesign()
    await drainIdle()

    expect(nested.directory).not.toHaveBeenCalled()

    $shellChoice.set(true)
    await drainIdle()
    stop()

    expect(nested.directory).toHaveBeenCalled()
  })

  it('warms nothing in the HUD, which has no rail', () => {
    win.hud = true

    try {
      $shellChoice.set(true)
      preloadRailPagesInRedesign()
      expect(idle.size).toBe(0)
    } finally {
      win.hud = false
    }
  })

  it('stops warming when the shell unmounts', async () => {
    preloadRailPagesWhenIdle()()
    await drainIdle()

    expect(nested.directory).not.toHaveBeenCalled()
  })
})
