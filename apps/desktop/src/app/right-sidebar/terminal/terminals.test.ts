// @vitest-environment jsdom
import { atom } from 'nanostores'
import { afterAll, beforeEach, describe, expect, it, vi } from 'vitest'

const STORAGE_KEY = 'hermes.desktop.terminals.v1'

async function loadTerminalStore() {
  const $currentCwd = atom('/workspace')

  vi.doMock('@/store/session', () => ({
    $currentCwd
  }))

  return { ...(await import('./terminals')), $currentCwd }
}

afterAll(() => {
  vi.doUnmock('@/store/session')
})

describe('terminal store persistence', () => {
  beforeEach(() => {
    window.localStorage.clear()
    vi.resetModules()
  })

  it('restores user tabs, active tab, and history on module load', async () => {
    window.localStorage.setItem(
      STORAGE_KEY,
      JSON.stringify({
        activeTerminalId: 'term-two',
        terminals: [
          { auto: false, cwd: '/repo/one', id: 'term-one', reviveBuffer: 'last output', title: 'zsh' },
          { auto: true, cwd: '/repo/two', id: 'term-two', title: 'Terminal' }
        ]
      })
    )

    const { $activeTerminalId, $terminals } = await loadTerminalStore()

    expect($activeTerminalId.get()).toBe('term-two')
    expect($terminals.get()).toEqual([
      { auto: false, cwd: '/repo/one', id: 'term-one', kind: 'user', reviveBuffer: 'last output', title: 'zsh' },
      { auto: true, cwd: '/repo/two', id: 'term-two', kind: 'user', title: 'Terminal' }
    ])
  })

  it('a restored tab keeps the gateway it recorded; a later adoption never moves it', async () => {
    const first = await loadTerminalStore()
    const nasTab = first.createTerminal('/repo', { connectionId: 'nas', profile: 'work' })
    const freshTab = first.createTerminal('/repo')

    // Relaunch: the SSH tab must not come back gateway-less (it would follow the Sessions pick).
    vi.resetModules()
    const { $terminals, adoptTerminalGateway } = await loadTerminalStore()

    expect($terminals.get().find(term => term.id === nasTab)).toMatchObject({ connectionId: 'nas', profile: 'work' })

    adoptTerminalGateway(nasTab, { connectionId: 'local' })
    adoptTerminalGateway(freshTab, { connectionId: 'local' })
    expect($terminals.get().find(term => term.id === nasTab)).toMatchObject({ connectionId: 'nas', profile: 'work' })
    expect($terminals.get().find(term => term.id === freshTab)?.connectionId).toBe('local')
  })

  it('persists user tabs and history synchronously, skipping agent mirrors', async () => {
    const { createTerminal, ensureAgentTerminal, renameTerminal, selectTerminal, updateTerminalReviveBuffer } =
      await loadTerminalStore()

    const userId = createTerminal('/repo')
    renameTerminal(userId, 'server')
    updateTerminalReviveBuffer(userId, 'recent scrollback')
    ensureAgentTerminal('proc-1', 'background task')
    selectTerminal(userId)

    // No flush/tick: persistence is synchronous, so the snapshot is already on
    // disk (this is what makes app-quit restore reliable).
    expect(JSON.parse(window.localStorage.getItem(STORAGE_KEY) ?? '{}')).toEqual({
      activeTerminalId: userId,
      terminals: [{ auto: false, cwd: '/repo', id: userId, reviveBuffer: 'recent scrollback', title: 'server' }]
    })
  })

  it('never attaches a revive buffer to an agent tab', async () => {
    const { $terminals, ensureAgentTerminal, updateTerminalReviveBuffer } = await loadTerminalStore()

    const agentId = ensureAgentTerminal('proc-1', 'background task')!
    const before = $terminals.get()
    updateTerminalReviveBuffer(agentId, 'should be ignored')
    expect($terminals.get()).toBe(before)

    expect($terminals.get().find(term => term.id === agentId)?.reviveBuffer).toBeUndefined()
    expect(window.localStorage.getItem(STORAGE_KEY)).toBeNull()
  })

  it('tail-trims an oversized revive buffer to stay under the storage budget', async () => {
    const { $terminals, createTerminal, updateTerminalReviveBuffer } = await loadTerminalStore()

    const userId = createTerminal('/repo')
    const huge = 'x'.repeat(60_000)
    updateTerminalReviveBuffer(userId, huge)

    const stored = $terminals.get().find(term => term.id === userId)?.reviveBuffer ?? ''
    expect(stored.length).toBeGreaterThan(0)
    expect(stored.length).toBeLessThan(huge.length)
    expect(stored).toBe(huge.slice(-stored.length))
  })

  it('does not republish an identical retained tail, including changes outside the cap', async () => {
    const { $terminals, createTerminal, updateTerminalReviveBuffer } = await loadTerminalStore()
    const id = createTerminal('/repo')
    const output = 'ANSI \u001b[32m界 café\u001b[0m\r\n'.repeat(4_000)
    updateTerminalReviveBuffer(id, output)
    const before = $terminals.get()
    const persisted = window.localStorage.getItem(STORAGE_KEY)

    updateTerminalReviveBuffer(id, output)
    expect($terminals.get()).toBe(before)
    updateTerminalReviveBuffer(id, `discarded prefix\r\n${output}`)
    expect($terminals.get()).toBe(before)
    expect(window.localStorage.getItem(STORAGE_KEY)).toBe(persisted)

    updateTerminalReviveBuffer(id, 'new output')
    expect(JSON.parse(window.localStorage.getItem(STORAGE_KEY) ?? '{}').terminals[0].reviveBuffer).toBe('new output')
  })

  it('ignores late snapshots after persistence negotiation or terminal closure', async () => {
    const { $terminals, closeTerminal, createTerminal, markTerminalPersistent, updateTerminalReviveBuffer } =
      await loadTerminalStore()

    const id = createTerminal('/repo')
    updateTerminalReviveBuffer(id, 'renderer history')
    markTerminalPersistent(id)
    const persistent = $terminals.get()
    const saved = window.localStorage.getItem(STORAGE_KEY)
    updateTerminalReviveBuffer(id, 'late local snapshot')
    expect($terminals.get()).toBe(persistent)
    expect(window.localStorage.getItem(STORAGE_KEY)).toBe(saved)

    closeTerminal(id)
    const closed = $terminals.get()
    updateTerminalReviveBuffer(id, 'late closed snapshot')
    expect($terminals.get()).toBe(closed)
    expect(window.localStorage.getItem(STORAGE_KEY)).toBeNull()
  })

  it('closing a just-opened tab returns to the tab it was opened from', async () => {
    const { $activeTerminalId, createTerminal, removeExitedTerminal, selectTerminal } = await loadTerminalStore()
    const [one, two, three] = [createTerminal('/r'), createTerminal('/r'), createTerminal('/r')]

    selectTerminal(one)
    removeExitedTerminal(createTerminal('/r'))
    expect($activeTerminalId.get()).toBe(one) // the slot rule would land on `three`

    // Fronting another tab first forgets the opener: the slot rule applies again.
    const four = createTerminal('/r')
    selectTerminal(two)
    selectTerminal(four)
    removeExitedTerminal(four)
    expect($activeTerminalId.get()).toBe(three)
  })

  it('clears remembered tabs when all terminals close', async () => {
    vi.useFakeTimers()

    try {
      const { closeAllTerminals, createTerminal, TERMINAL_CLOSE_UNDO_MS } = await loadTerminalStore()

      createTerminal('/repo')
      expect(window.localStorage.getItem(STORAGE_KEY)).not.toBeNull()

      closeAllTerminals()
      vi.advanceTimersByTime(TERMINAL_CLOSE_UNDO_MS)
      expect(window.localStorage.getItem(STORAGE_KEY)).toBeNull()
    } finally {
      vi.useRealTimers()
    }
  })

  it('a closed tab leaves the rail at once, Undo brings the same tab back, and the shell ends only after the window', async () => {
    vi.useFakeTimers()

    try {
      const store = await loadTerminalStore()
      const { $notifications } = await import('@/store/notifications')
      const [one, two] = [store.createTerminal('/r'), store.createTerminal('/r')]
      const listed = () => store.$listedTerminals.get().map(term => term.id)
      const kept = () => store.$terminals.get().map(term => term.id)

      store.closeTerminalsWithUndo([two])
      // Hidden but still mounted: the shell is alive for Undo.
      expect(listed()).toEqual([one])
      expect(kept()).toEqual([one, two])
      expect(store.$activeTerminalId.get()).toBe(one)

      const undo = $notifications.get().find(item => item.action)?.action
      undo?.onClick()
      expect(listed()).toEqual([one, two])
      expect(store.$activeTerminalId.get()).toBe(two)

      // An undone close never ends the shell later.
      vi.advanceTimersByTime(store.TERMINAL_CLOSE_UNDO_MS)
      expect(kept()).toEqual([one, two])

      store.closeTerminalsWithUndo([two])
      vi.advanceTimersByTime(store.TERMINAL_CLOSE_UNDO_MS - 1)
      expect(kept()).toEqual([one, two])
      vi.advanceTimersByTime(1)
      expect(kept()).toEqual([one])
      expect(listed()).toEqual([one])
    } finally {
      vi.useRealTimers()
    }
  })

  it('restores and persists the last observed cwd so a reopened tab lands where the user cd-d', async () => {
    window.localStorage.setItem(
      STORAGE_KEY,
      JSON.stringify({
        activeTerminalId: 'term-one',
        terminals: [{ auto: false, cwd: '/repo', id: 'term-one', restoreCwd: '/repo/packages/api', title: 'zsh' }]
      })
    )

    const { $terminals, updateTerminalRestoreCwd } = await loadTerminalStore()

    expect($terminals.get()[0]?.restoreCwd).toBe('/repo/packages/api')

    updateTerminalRestoreCwd('term-one', '/repo/packages/web')
    expect($terminals.get()[0]?.restoreCwd).toBe('/repo/packages/web')
    expect(JSON.parse(window.localStorage.getItem(STORAGE_KEY) ?? '{}').terminals[0].restoreCwd).toBe(
      '/repo/packages/web'
    )
  })

  it('never attaches a restore cwd to an agent tab and ignores empty values', async () => {
    const { $terminals, createTerminal, ensureAgentTerminal, updateTerminalRestoreCwd } = await loadTerminalStore()

    const userId = createTerminal('/repo')
    const agentId = ensureAgentTerminal('proc-1', 'background task')!

    updateTerminalRestoreCwd(agentId, '/somewhere')
    updateTerminalRestoreCwd(userId, '   ')

    expect($terminals.get().find(term => term.id === agentId)?.restoreCwd).toBeUndefined()
    expect($terminals.get().find(term => term.id === userId)?.restoreCwd).toBeUndefined()
  })
})

describe('session cwd → terminal tab linking', () => {
  beforeEach(() => {
    window.localStorage.clear()
    vi.resetModules()
  })

  it('re-selects the tab already pointed at the new session cwd (trailing slash tolerated)', async () => {
    const { $activeTerminalId, $currentCwd, createTerminal } = await loadTerminalStore()

    const repoTab = createTerminal('/repo')
    const otherTab = createTerminal('/elsewhere')
    expect($activeTerminalId.get()).toBe(otherTab)

    $currentCwd.set('/repo/')
    expect($activeTerminalId.get()).toBe(repoTab)
  })

  it('matches the live shell cwd (restoreCwd) over the launch dir', async () => {
    const { $activeTerminalId, $currentCwd, createTerminal, updateTerminalRestoreCwd } = await loadTerminalStore()

    const movedTab = createTerminal('/repo')
    updateTerminalRestoreCwd(movedTab, '/repo/packages/api')
    const otherTab = createTerminal('/elsewhere')
    expect($activeTerminalId.get()).toBe(otherTab)

    $currentCwd.set('/repo/packages/api')
    expect($activeTerminalId.get()).toBe(movedTab)

    // The launch dir no longer describes where that shell lives.
    $currentCwd.set('/repo')
    expect($activeTerminalId.get()).toBe(movedTab)
  })

  it('leaves the active tab alone when no tab lives in the session cwd or the cwd is empty', async () => {
    const { $activeTerminalId, $currentCwd, createTerminal } = await loadTerminalStore()

    createTerminal('/repo')
    const activeTab = createTerminal('/elsewhere')

    $currentCwd.set('/unrelated')
    expect($activeTerminalId.get()).toBe(activeTab)

    $currentCwd.set('')
    expect($activeTerminalId.get()).toBe(activeTab)
  })

  it('stays put when the active tab already lives in the target cwd, and never matches agent tabs', async () => {
    const { $activeTerminalId, $currentCwd, createTerminal, ensureAgentTerminal, selectTerminal } =
      await loadTerminalStore()

    const first = createTerminal('/repo')
    const second = createTerminal('/repo')
    ensureAgentTerminal('proc-1', 'background task')
    selectTerminal(second)

    // Both tabs match; the one already active keeps focus (no first-match steal).
    $currentCwd.set('/repo')
    expect($activeTerminalId.get()).toBe(second)

    selectTerminal(first)
    $currentCwd.set('/repo')
    expect($activeTerminalId.get()).toBe(first)
  })

  it("selects the session's own host's tab when two hosts share the path", async () => {
    const { $activeTerminalId, $currentCwd, bindTerminalDefaultGateway, createTerminal } = await loadTerminalStore()
    const $host = atom<{ connectionId: string } | undefined>({ connectionId: 'nas' })
    bindTerminalDefaultGateway($host)

    const nasTab = createTerminal('/repo', { connectionId: 'nas', profile: 'default' })
    const localTab = createTerminal('/repo', { connectionId: 'local' })
    createTerminal('/elsewhere', { connectionId: 'local' })

    // The NAS session's /repo is the NAS tab, never This device's /repo.
    $currentCwd.set('/repo')
    expect($activeTerminalId.get()).toBe(nasTab)

    // An active tab on the wrong host with the same path does not keep focus,
    // even though the path string never changes.
    $host.set({ connectionId: 'local' })
    $currentCwd.set('/repo')
    expect($activeTerminalId.get()).toBe(localTab)

    $host.set({ connectionId: 'nas' })
    $currentCwd.set('/repo')
    expect($activeTerminalId.get()).toBe(nasTab)
  })
})

describe('shared WebGL atlas refresh fan-out', () => {
  beforeEach(() => {
    window.localStorage.clear()
    vi.resetModules()
  })

  it('coalesces multiple requests into one frame and drops unregistered terminals', async () => {
    const { redrawAllTerminals, registerWebglRefresh } = await loadTerminalStore()

    const termA = { refresh: vi.fn(), rows: 24 }
    const termB = { refresh: vi.fn(), rows: 24 }
    const getWebgl = () => ({ clearTextureAtlas: vi.fn() }) as never
    const unregister = registerWebglRefresh(termA as never, getWebgl)
    registerWebglRefresh(termB as never, getWebgl)

    // A theme switch fires one redraw request per mounted terminal; they must
    // coalesce into a single atlas clear/refresh pass.
    redrawAllTerminals()
    redrawAllTerminals()
    expect(termA.refresh).not.toHaveBeenCalled()
    expect(termB.refresh).not.toHaveBeenCalled()

    await new Promise<void>(resolve => {
      requestAnimationFrame(() => resolve())
    })

    expect(termA.refresh).toHaveBeenCalledTimes(1)
    expect(termB.refresh).toHaveBeenCalledTimes(1)

    // A terminal that disposes (tab close) must stop being refreshed.
    unregister()
    redrawAllTerminals()
    await new Promise<void>(resolve => {
      requestAnimationFrame(() => resolve())
    })

    expect(termA.refresh).toHaveBeenCalledTimes(1)
    expect(termB.refresh).toHaveBeenCalledTimes(2)
  })

  it('drops a terminal unregistered while a refresh frame is pending', async () => {
    const { redrawAllTerminals, registerWebglRefresh } = await loadTerminalStore()

    const termA = { refresh: vi.fn(), rows: 24 }
    const termB = { refresh: vi.fn(), rows: 24 }
    const getWebgl = () => ({ clearTextureAtlas: vi.fn() }) as never
    registerWebglRefresh(termA as never, getWebgl)
    const unregister = registerWebglRefresh(termB as never, getWebgl)

    // Both are pending in the same frame; second disposes before it flushes.
    redrawAllTerminals()
    unregister()
    await new Promise<void>(resolve => {
      requestAnimationFrame(() => resolve())
    })

    expect(termA.refresh).toHaveBeenCalledTimes(1)
    expect(termB.refresh).not.toHaveBeenCalled()
  })

  it('skips the caller terminal so it is not force-cleared through the fan-out', async () => {
    const { redrawAllTerminals, registerWebglRefresh } = await loadTerminalStore()

    const caller = { refresh: vi.fn(), rows: 24 }
    const sibling = { refresh: vi.fn(), rows: 24 }
    const getWebgl = () => ({ clearTextureAtlas: vi.fn() }) as never
    registerWebglRefresh(caller as never, getWebgl)
    registerWebglRefresh(sibling as never, getWebgl)

    // A font change clears the caller inline (applyTerminalFontFamily), so the
    // fan-out must not re-clear it — only the siblings sharing the atlas.
    redrawAllTerminals(caller as never)
    await new Promise<void>(resolve => {
      requestAnimationFrame(() => resolve())
    })

    expect(caller.refresh).not.toHaveBeenCalled()
    expect(sibling.refresh).toHaveBeenCalledTimes(1)
  })

  it('clears all atlases before refreshing any terminal (two-phase ordering)', async () => {
    const { redrawAllTerminals, registerWebglRefresh } = await loadTerminalStore()

    // Track operation order across terminals sharing one atlas.
    const ops: string[] = []
    const sharedAtlas = { clearTextureAtlas: () => ops.push('clear') }
    const getWebgl = () => sharedAtlas as never

    const termA = {
      refresh: () => ops.push('refresh-A'),
      rows: 24
    }

    const termB = {
      refresh: () => ops.push('refresh-B'),
      rows: 24
    }

    registerWebglRefresh(termA as never, getWebgl)
    registerWebglRefresh(termB as never, getWebgl)

    redrawAllTerminals()
    await new Promise<void>(resolve => {
      requestAnimationFrame(() => resolve())
    })

    // Both clears must precede both refreshes. If a clear ran after a refresh,
    // that terminal's rebuilt model would reference freed atlas rows.
    const clearIndices = ops.map((op, i) => (op === 'clear' ? i : -1)).filter(i => i >= 0)
    const refreshIndices = ops.map((op, i) => (op.startsWith('refresh-') ? i : -1)).filter(i => i >= 0)

    expect(clearIndices).toHaveLength(2)
    expect(refreshIndices).toHaveLength(2)
    expect(Math.max(...clearIndices)).toBeLessThan(Math.min(...refreshIndices))
  })

  it('keeps refreshing siblings when one terminal atlas clear throws', async () => {
    const { redrawAllTerminals, registerWebglRefresh } = await loadTerminalStore()

    const broken = { refresh: vi.fn(), rows: 24 }
    const healthy = { refresh: vi.fn(), rows: 24 }
    const getWebgl = () => ({ clearTextureAtlas: vi.fn() }) as never

    const getDeadWebgl = () =>
      ({
        clearTextureAtlas: () => {
          throw new Error('webgl context lost')
        }
      }) as never

    registerWebglRefresh(broken as never, getDeadWebgl)
    registerWebglRefresh(healthy as never, getWebgl)

    // A post-context-loss clear must not abort the fan-out: the sibling still
    // needs its rebuild, and the thrower still needs its own repaint.
    redrawAllTerminals()
    await new Promise<void>(resolve => {
      requestAnimationFrame(() => resolve())
    })

    expect(broken.refresh).toHaveBeenCalledTimes(1)
    expect(healthy.refresh).toHaveBeenCalledTimes(1)
  })

  it('rebuilds every registered terminal after a system resume', async () => {
    let powerResumed: (() => void) | undefined

    // The store subscribes to the main process's powerMonitor broadcast at
    // import time (same pattern as store/power.ts), so the mock must exist
    // before the module loads.
    window.hermesDesktop = {
      onPowerResume: vi.fn((callback: () => void) => {
        powerResumed = callback

        return () => {}
      })
    } as never

    try {
      await loadTerminalStore()

      const termA = { refresh: vi.fn(), rows: 24 }
      const termB = { refresh: vi.fn(), rows: 24 }
      const getWebgl = () => ({ clearTextureAtlas: vi.fn() }) as never
      const { registerWebglRefresh } = await import('./terminals')

      registerWebglRefresh(termA as never, getWebgl)
      registerWebglRefresh(termB as never, getWebgl)

      // macOS can evict the glyph textures on wake WITHOUT firing
      // webglcontextlost; the resume broadcast must trigger a full rebuild.
      powerResumed!()
      await new Promise<void>(resolve => {
        requestAnimationFrame(() => resolve())
      })

      expect(termA.refresh).toHaveBeenCalledTimes(1)
      expect(termB.refresh).toHaveBeenCalledTimes(1)
    } finally {
      Reflect.deleteProperty(window, 'hermesDesktop')
    }
  })
})
