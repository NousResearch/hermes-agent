// @vitest-environment jsdom
import type { PointerEvent as ReactPointerEvent } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { group, split } from '@/components/pane-shell/tree/model'
import { $activeTreeGroup, $layoutTree, closeTreePane } from '@/components/pane-shell/tree/store'
import { $pinnedSessionIds } from '@/store/layout'
import { requestFreshSession } from '@/store/profile'
import { moveSessionToProject, projectIdForCwd } from '@/store/projects'
import { $selectedStoredSessionId, $sessions } from '@/store/session'
import { $sessionTiles, nextSessionTileForWorkspace, openSessionTile } from '@/store/session-states'
import { $shellChoice } from '@/store/shell-variant'

import { requestComposerInsertRefs } from './composer/focus'
import { startSessionDrag } from './session-drag'
import { NO_PROJECT_ID } from './sidebar/projects/workspace-groups'

/**
 * A session drop resolves its target by rect-testing the chat surfaces in the
 * document. A tab group keeps inactive tabs MOUNTED with their layout box
 * intact, so a background tab's rect is identical to the foreground tab's —
 * the drop has to land on the tab the user can actually see.
 */

vi.mock('@/store/session-states', async importOriginal => {
  const { atom } = await import('nanostores')

  return {
    ...(await importOriginal<Record<string, unknown>>()),
    $botChatScopes: atom({}),
    $sessionTiles: atom([]),
    nextSessionTileForWorkspace: vi.fn(() => null),
    openSessionTile: vi.fn()
  }
})
vi.mock('@/store/profile', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  requestFreshSession: vi.fn()
}))
vi.mock('@/components/pane-shell/tree/store', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  closeTreePane: vi.fn()
}))
vi.mock('./composer/focus', () => ({ requestComposerInsertRefs: vi.fn() }))
vi.mock('@/store/projects', () => ({
  moveSessionToProject: vi.fn().mockResolvedValue(undefined),
  projectIdForCwd: vi.fn(() => null)
}))
vi.mock('@/store/notifications', () => ({ notifyError: vi.fn() }))

const ZONE = { left: 0, top: 0, right: 1000, bottom: 800 }
const COMPOSER = { left: 100, top: 700, right: 900, bottom: 780 }

const stubRect = (el: Element, box: { left: number; top: number; right: number; bottom: number }) => {
  el.getBoundingClientRect = () =>
    ({ ...box, width: box.right - box.left, height: box.bottom - box.top, x: box.left, y: box.top }) as DOMRect
}

/** The workspace tab kept alive behind an active session tile tab. */
function mountStackedTabs() {
  document.body.innerHTML = `
    <div data-tree-group="g1">
      <div data-pane-hidden>
        <div data-session-anchor="workspace" data-composer-target="main">
          <div data-slot="composer-root"></div>
        </div>
      </div>
      <div>
        <div data-session-anchor="session-tile:visible" data-composer-target="tile:visible">
          <div data-slot="composer-root"></div>
        </div>
      </div>
    </div>
    <div id="row"></div>
  `

  stubRect(document.querySelector('[data-tree-group]')!, ZONE)

  for (const surface of document.querySelectorAll('[data-session-anchor]')) {
    stubRect(surface, ZONE)
  }

  for (const composer of document.querySelectorAll('[data-slot="composer-root"]')) {
    stubRect(composer, COMPOSER)
  }

  $layoutTree.set(group(['workspace', 'session-tile:visible'], { id: 'g1' }))

  return document.getElementById('row')!
}

/** Press on `source`, drag to (x, y), release. The drag session flushes its
 *  pending move synchronously on release, so no frame wait is needed. */
function dragTo(source: HTMLElement, x: number, y: number, opts?: Parameters<typeof startSessionDrag>[2]) {
  startSessionDrag(
    { id: 'dragged', profile: 'default', title: 'Dragged chat' },
    {
      button: 0,
      clientX: 0,
      clientY: 0,
      currentTarget: source,
      pointerId: 1
    } as unknown as ReactPointerEvent<HTMLElement>,
    opts
  )

  window.dispatchEvent(new MouseEvent('pointermove', { bubbles: true, clientX: x, clientY: y }))
  window.dispatchEvent(new MouseEvent('pointerup', { bubbles: true, clientX: x, clientY: y }))
}

beforeEach(() => {
  vi.clearAllMocks()
})

afterEach(() => {
  document.body.innerHTML = ''
  $layoutTree.set(null)
  $activeTreeGroup.set(null)
  $shellChoice.set(null)
  $selectedStoredSessionId.set(null)
  $sessionTiles.set([])
  $sessions.set([])
  $pinnedSessionIds.set([])
})

describe('session drop targeting across stacked tabs', () => {
  it.each([
    { active: 'workspace', dropX: 980, expected: ['session-tile:visible', 'workspace'] },
    { active: 'session-tile:visible', dropX: 980, expected: ['session-tile:visible', 'workspace'] },
    { active: 'workspace', dropX: 20, expected: ['workspace', 'session-tile:visible'] },
    { active: 'session-tile:visible', dropX: 20, expected: ['workspace', 'session-tile:visible'] }
  ])('places the main tab at $dropX with $active active', ({ active, dropX, expected }) => {
    const row = mountStackedTabs()
    const panes = ['workspace', 'session-tile:visible']
    const zone = document.querySelector<HTMLElement>('[data-tree-group]')!
    const strip = document.createElement('div')
    strip.dataset.zoneTabstrip = 'g1'
    strip.innerHTML = panes.map(id => `<div data-tree-tab="${id}"></div>`).join('')
    zone.appendChild(strip)
    stubRect(strip, { left: 0, top: 0, right: 1000, bottom: 40 })
    for (const [index, tab] of [...strip.children].entries()) {
      stubRect(tab, { left: index * 160, top: 0, right: (index + 1) * 160, bottom: 40 })
    }
    for (const surface of zone.querySelectorAll<HTMLElement>('[data-session-anchor]')) {
      surface.parentElement!.toggleAttribute('data-pane-hidden', surface.dataset.sessionAnchor !== active)
    }
    $layoutTree.set(group(panes, { id: 'g1', active }))
    $selectedStoredSessionId.set('dragged')

    const opts = { onTap: vi.fn(), sourcePane: 'workspace' as const }
    dragTo(row, dropX, 20, opts)

    expect($layoutTree.get()).toMatchObject({ panes: expected })
    expect($selectedStoredSessionId.get()).toBe('dragged')
    expect(openSessionTile).not.toHaveBeenCalled()
    expect(requestFreshSession).not.toHaveBeenCalled()
    expect(closeTreePane).not.toHaveBeenCalled()
    expect(requestComposerInsertRefs).not.toHaveBeenCalled()
  })

  it('splits the main tab out when it is dropped on an edge', () => {
    const row = mountStackedTabs()
    $layoutTree.set(group(['workspace', 'session-tile:visible'], { id: 'g1', active: 'session-tile:visible' }))
    $selectedStoredSessionId.set('dragged')

    dragTo(row, 980, 400, { sourcePane: 'workspace' })

    expect($layoutTree.get()).toMatchObject({
      children: [{ panes: ['session-tile:visible'] }, { panes: ['workspace'] }],
      orientation: 'row'
    })
    expect($selectedStoredSessionId.get()).toBe('dragged')
    expect(openSessionTile).not.toHaveBeenCalled()
  })

  it('links into the visible tab’s composer, not the tab kept alive behind it', () => {
    const row = mountStackedTabs()

    dragTo(row, 500, 740)

    expect(requestComposerInsertRefs).toHaveBeenCalledWith(expect.anything(), { target: 'tile:visible' })
  })

  it('docks a split against the visible tab’s pane', () => {
    const row = mountStackedTabs()

    dragTo(row, 980, 400)

    expect(openSessionTile).toHaveBeenCalledWith('dragged', 'right', 'session-tile:visible', undefined)
    expect(requestComposerInsertRefs).not.toHaveBeenCalled()
  })

  it('targets a newly dropped Portal split instead of the drag source', () => {
    const row = mountStackedTabs()
    $shellChoice.set(true)
    $activeTreeGroup.set('g1')
    vi.mocked(openSessionTile).mockImplementationOnce(id => {
      $layoutTree.set(split('row', [$layoutTree.get()!, group([`session-tile:${id}`], { id: 'destination' })]))
    })

    dragTo(row, 980, 400)

    expect($activeTreeGroup.get()).toBe('destination')
  })

  it('targets the destination stack when dropping a tab onto another Portal group strip', () => {
    document.body.innerHTML = `
      <div data-tree-group="left">
        <div data-zone-tabstrip="left">
          <div data-tree-tab="workspace"></div>
        </div>
        <div data-session-anchor="workspace" data-composer-target="main">
          <div data-slot="composer-root"></div>
        </div>
      </div>
      <div data-tree-group="right">
        <div data-session-anchor="session-tile:stay" data-composer-target="tile:stay">
          <div data-slot="composer-root"></div>
        </div>
      </div>
      <div id="row"></div>
    `
    stubRect(document.querySelector('[data-tree-group="left"]')!, { bottom: 800, left: 0, right: 500, top: 0 })
    stubRect(document.querySelector('[data-zone-tabstrip="left"]')!, { bottom: 40, left: 0, right: 500, top: 0 })
    stubRect(document.querySelector('[data-tree-tab="workspace"]')!, { bottom: 40, left: 0, right: 160, top: 0 })
    stubRect(document.querySelector('[data-session-anchor="workspace"]')!, { bottom: 800, left: 0, right: 500, top: 40 })
    stubRect(document.querySelector('[data-tree-group="right"]')!, { bottom: 800, left: 500, right: 1000, top: 0 })
    stubRect(document.querySelector('[data-session-anchor="session-tile:stay"]')!, { bottom: 800, left: 500, right: 1000, top: 40 })
    $shellChoice.set(true)
    $activeTreeGroup.set('right')
    $layoutTree.set(
      split('row', [
        group(['workspace'], { id: 'left' }),
        group(['session-tile:dragged', 'session-tile:stay'], { id: 'right' })
      ])
    )
    vi.mocked(openSessionTile).mockImplementationOnce(id => {
      $layoutTree.set(
        split('row', [
          group(['workspace', `session-tile:${id}`], { active: `session-tile:${id}`, id: 'left' }),
          group(['session-tile:stay'], { id: 'right' })
        ])
      )
    })

    dragTo(document.getElementById('row')!, 220, 20)

    expect(openSessionTile).toHaveBeenCalledWith('dragged', 'center', 'workspace', null)
    expect($activeTreeGroup.get()).toBe('left')
  })

  it('commits nothing over a zone that hosts no chat surface', () => {
    mountStackedTabs()
    $layoutTree.set(group(['terminal'], { id: 'g1' }))

    dragTo(document.getElementById('row')!, 500, 740)

    expect(requestComposerInsertRefs).not.toHaveBeenCalled()
    expect(openSessionTile).not.toHaveBeenCalled()
  })

  // Standing side chrome hosts no main tile, so a session has nowhere to land
  // there. That refusal is load-bearing twice over: the sidebar row runs the
  // reorder off the SAME press, so the deny is what leaves the list to it,
  // and ZoneDropOverlay keys off the same test to stay dark over those zones
  // instead of outlining a drop that would only be refused.
  it('commits nothing over the sidebar, leaving the region to the reorder', () => {
    mountStackedTabs()
    $layoutTree.set(group(['sessions'], { id: 'g1' }))

    dragTo(document.getElementById('row')!, 120, 400)

    expect(requestComposerInsertRefs).not.toHaveBeenCalled()
    expect(openSessionTile).not.toHaveBeenCalled()
  })

  // Dragging MAIN's own tab is a move: once the tile exists, main hands the
  // chat over instead of keeping a second copy of the same transcript.
  it('vacates main after its own tab is dropped as a split', () => {
    const row = mountStackedTabs()
    $selectedStoredSessionId.set('dragged')
    vi.mocked(openSessionTile).mockImplementation(id => {
      $sessionTiles.set([{ dir: 'right', storedSessionId: id, workspaceMode: 'bots' }] as never)
    })
    vi.mocked(nextSessionTileForWorkspace).mockReturnValue('visible')

    dragTo(row, 980, 400)

    expect(closeTreePane).toHaveBeenCalledWith('workspace')
    expect(requestFreshSession).not.toHaveBeenCalled()
  })

  it('drops main to a fresh draft when nothing else can shift in', () => {
    const row = mountStackedTabs()
    $selectedStoredSessionId.set('dragged')
    vi.mocked(openSessionTile).mockImplementation(id => {
      $sessionTiles.set([{ dir: 'right', storedSessionId: id, workspaceMode: 'bots' }] as never)
    })
    vi.mocked(nextSessionTileForWorkspace).mockReturnValue('dragged')

    dragTo(row, 980, 400)

    expect(requestFreshSession).toHaveBeenCalled()
    expect(closeTreePane).not.toHaveBeenCalled()
  })
})

/** A sidebar project row, exactly as `ProjectOverviewRow` tags it. */
function mountProjectRow(id: string, box = { left: 0, top: 0, right: 200, bottom: 40 }) {
  const row = document.createElement('div')
  row.dataset.sessionsProject = id
  document.body.appendChild(row)
  stubRect(row, box)

  return row
}

describe('session drop targeting onto a sidebar project row', () => {
  beforeEach(() => {
    $sessions.set([{ id: 'dragged', cwd: '', _lineage_root_id: null } as never])
  })

  it('moves the dragged session to the project row it is dropped on', () => {
    mountStackedTabs()
    $layoutTree.set(group(['sessions'], { id: 'g1' }))
    mountProjectRow('proj-a')

    dragTo(document.getElementById('row')!, 100, 20)

    expect(moveSessionToProject).toHaveBeenCalledWith('dragged', 'proj-a', 'default')
    // A resolved project-row target takes priority: nothing else commits.
    expect(openSessionTile).not.toHaveBeenCalled()
    expect(requestComposerInsertRefs).not.toHaveBeenCalled()
  })

  it('is not a target for Home — there is no folder to move into', () => {
    mountStackedTabs()
    $layoutTree.set(group(['sessions'], { id: 'g1' }))
    mountProjectRow(NO_PROJECT_ID)

    dragTo(document.getElementById('row')!, 100, 20)

    expect(moveSessionToProject).not.toHaveBeenCalled()
  })

  it('is not a target for the session’s own current project', () => {
    mountStackedTabs()
    $layoutTree.set(group(['sessions'], { id: 'g1' }))
    mountProjectRow('proj-a')
    vi.mocked(projectIdForCwd).mockReturnValue('proj-a')
    $sessions.set([{ id: 'dragged', cwd: '/repos/proj-a', _lineage_root_id: null } as never])

    dragTo(document.getElementById('row')!, 100, 20)

    expect(moveSessionToProject).not.toHaveBeenCalled()
  })
})

/** The sidebar Pinned section, exactly as `SidebarSessionsSection` tags it. */
function mountPinnedSection(box = { left: 0, top: 0, right: 200, bottom: 120 }) {
  const section = document.createElement('div')
  section.setAttribute('data-session-pin-drop', '')
  document.body.appendChild(section)
  stubRect(section, box)

  return section
}

describe('session drop targeting onto the Pinned section', () => {
  beforeEach(() => {
    mountStackedTabs()
    $layoutTree.set(group(['sessions'], { id: 'g1' }))
  })

  it('pins the dragged session under its durable lineage id', () => {
    $sessions.set([{ id: 'dragged', cwd: '', _lineage_root_id: 'root-1' } as never])
    mountPinnedSection()

    dragTo(document.getElementById('row')!, 100, 20)

    expect($pinnedSessionIds.get()).toEqual(['root-1'])
    expect(openSessionTile).not.toHaveBeenCalled()
    expect(requestComposerInsertRefs).not.toHaveBeenCalled()
  })

  it('lights the section while hovered and clears it on release', async () => {
    const section = mountPinnedSection()
    const row = document.getElementById('row')!

    startSessionDrag({ id: 'dragged', profile: 'default', title: 'Dragged chat' }, {
      button: 0,
      clientX: 0,
      clientY: 0,
      currentTarget: row,
      pointerId: 1
    } as unknown as ReactPointerEvent<HTMLElement>)
    window.dispatchEvent(new MouseEvent('pointermove', { bubbles: true, clientX: 100, clientY: 20 }))
    await new Promise(resolve => requestAnimationFrame(resolve))
    expect(section.getAttribute('data-session-drop-hover')).toBe('true')

    window.dispatchEvent(new MouseEvent('pointerup', { bubbles: true, clientX: 100, clientY: 20 }))
    expect(section.hasAttribute('data-session-drop-hover')).toBe(false)
  })

  it('keeps an already-pinned session in place when its tile tab is dropped on Pinned', () => {
    $sessions.set([{ id: 'dragged', cwd: '', _lineage_root_id: 'root-1' } as never])
    $pinnedSessionIds.set(['root-1', 'other'])
    const section = mountPinnedSection()

    dragTo(document.getElementById('row')!, 100, 20)

    expect($pinnedSessionIds.get()).toEqual(['root-1', 'other'])
    expect(section.hasAttribute('data-session-drop-hover')).toBe(false)
  })

  it('is not a target for a row dragged from inside Pinned — that reorders', () => {
    const section = mountPinnedSection()
    const row = document.getElementById('row')!
    section.appendChild(row)

    dragTo(row, 100, 20)

    expect($pinnedSessionIds.get()).toEqual([])
  })
})

describe('session drop targeting from Pinned back onto a session list', () => {
  beforeEach(() => {
    mountStackedTabs()
    $layoutTree.set(group(['sessions'], { id: 'g1' }))
    $sessions.set([{ id: 'dragged', cwd: '', _lineage_root_id: 'root-1' } as never])
    $pinnedSessionIds.set(['root-1'])
  })

  /** A pinned row sitting in Pinned (top), above the Recents list (below). */
  function mountPinnedAndList() {
    const pinned = mountPinnedSection({ left: 0, top: 0, right: 200, bottom: 100 })
    const row = document.getElementById('row')!
    pinned.appendChild(row)
    const list = document.createElement('div')
    list.setAttribute('data-session-unpin-drop', '')
    document.body.appendChild(list)
    stubRect(list, { left: 0, top: 100, right: 200, bottom: 600 })

    return row
  }

  it('unpins a pinned row dropped onto the session list', () => {
    dragTo(mountPinnedAndList(), 100, 300)

    expect($pinnedSessionIds.get()).toEqual([])
    expect(openSessionTile).not.toHaveBeenCalled()
  })

  it('leaves the pin alone when the pinned row is dropped back inside Pinned', () => {
    dragTo(mountPinnedAndList(), 100, 50)

    expect($pinnedSessionIds.get()).toEqual(['root-1'])
  })

  it('never unpins a row that was not dragged out of Pinned', () => {
    mountPinnedAndList()
    const outside = document.createElement('div')
    document.body.appendChild(outside)

    dragTo(outside, 100, 300)

    expect($pinnedSessionIds.get()).toEqual(['root-1'])
  })
})
