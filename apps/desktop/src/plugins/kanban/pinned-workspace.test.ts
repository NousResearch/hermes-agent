import { host } from '@hermes/plugin-sdk'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { $pinnedBoards, setBoardPinned } from './api'
import { boardTabId, resetPinnedWorkspaceTabs, syncPinnedWorkspaceTabs } from './pinned-workspace'

const opened: { close: ReturnType<typeof vi.fn>; id: string; title?: string }[] = []

afterEach(() => {
  resetPinnedWorkspaceTabs()
  $pinnedBoards.set([])
  opened.length = 0
})

function installOpen() {
  host.openWorkspace = (id, options) => {
    const close = vi.fn()

    opened.push({ close, id, title: options.title })
    options.onClose && close.mockImplementation(options.onClose)

    return close
  }
}

describe('pinned boards as workspace tabs', () => {
  it('opens one tab per pinned slug, locked to that slug, and does not stack them', () => {
    installOpen()
    $pinnedBoards.set(['contable', 'app360'])

    syncPinnedWorkspaceTabs({ app360: 'App360', contable: 'Contable' })

    expect(opened.map(tab => tab.id)).toEqual([boardTabId('local', 'contable'), boardTabId('local', 'app360')])
    expect(opened.map(tab => tab.title)).toEqual(['Contable', 'App360'])
    expect(new Set(opened.map(tab => tab.id)).size).toBe(2)

    syncPinnedWorkspaceTabs()
    expect(opened).toHaveLength(2)
  })

  it('closing a tab unpins that board and leaves the other tab open', () => {
    installOpen()
    $pinnedBoards.set(['contable', 'app360'])
    syncPinnedWorkspaceTabs()

    opened[0].close()

    expect($pinnedBoards.get()).toEqual(['app360'])
    expect(opened[1].close).not.toHaveBeenCalled()
  })

  it('unpinning closes that tab', () => {
    installOpen()
    $pinnedBoards.set(['contable', 'app360'])
    syncPinnedWorkspaceTabs()

    setBoardPinned('contable', false)
    syncPinnedWorkspaceTabs()

    expect(opened[0].close).toHaveBeenCalledOnce()
    expect(opened[1].close).not.toHaveBeenCalled()
  })
})
