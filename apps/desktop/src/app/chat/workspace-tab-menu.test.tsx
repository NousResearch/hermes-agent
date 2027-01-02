// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'

import { findGroupOfPane, group } from '@/components/pane-shell/tree/model'
import { $hiddenTreePanes, $layoutTree } from '@/components/pane-shell/tree/store'
import { registry } from '@/contrib/registry'
import { setInterfaceMode } from '@/store/interface-mode'
import { $selectedStoredSessionId, $sessions } from '@/store/session'
import { $shellChoice } from '@/store/shell-variant'
import { stubMenuDomApis } from '@/test/jsdom'
import type { SessionInfo } from '@/types/hermes'

import { WorkspaceTabMenu } from './session-tile'

const row = (id: string, title: string): SessionInfo =>
  ({
    cwd: null,
    ended_at: null,
    id,
    input_tokens: 0,
    is_active: true,
    last_active: 1,
    message_count: 1,
    model: null,
    output_tokens: 0,
    parent_session_id: null,
    preview: null,
    source: 'desktop',
    started_at: 1,
    title,
    tool_call_count: 0
  }) as SessionInfo

const disposers: (() => void)[] = []

function registerPane(id: string, placement: 'main' | 'right', title: string) {
  disposers.push(
    registry.register({
      area: 'panes',
      data: { placement },
      id,
      render: () => null,
      title
    })
  )
}

function renderMainTabMenu() {
  return render(
    <WorkspaceTabMenu>
      <button type="button">Main chat</button>
    </WorkspaceTabMenu>
  )
}

async function openMenu() {
  fireEvent.contextMenu(screen.getByRole('button', { name: 'Main chat' }))

  return screen.findByRole('menu')
}

function closeMenu() {
  fireEvent.keyDown(screen.getByRole('menu'), { key: 'Escape' })
}

function mainTabStrip() {
  const tree = $layoutTree.get()

  return tree ? findGroupOfPane(tree, 'workspace')?.tabStrip : undefined
}

describe('WorkspaceTabMenu Hide tab bar', () => {
  beforeEach(() => {
    stubMenuDomApis()
    $hiddenTreePanes.set(new Set())
    $sessions.set([row('s1', 'Main chat'), row('s2', 'Second chat')])
    $selectedStoredSessionId.set('s1')
    registerPane('workspace', 'main', 'Main chat')
    registerPane('session-tile:s2', 'main', 'Second chat')
    registerPane('files', 'right', 'Files')
  })

  afterEach(() => {
    cleanup()
    disposers.splice(0).forEach(dispose => dispose())
    $hiddenTreePanes.set(new Set())
    $layoutTree.set(null)
    $selectedStoredSessionId.set(null)
    $sessions.set([])
    $shellChoice.set(null)
    setInterfaceMode('simple')
  })

  it.each(['advanced', 'simple'] as const)(
    'omits Hide tab bar in Portal %s mode with two chat tabs active on workspace',
    async mode => {
      $shellChoice.set(true)
      setInterfaceMode(mode)
      $layoutTree.set(group(['workspace', 'session-tile:s2'], { active: 'workspace', id: 'main' }))

      renderMainTabMenu()
      await openMenu()

      expect(screen.queryByRole('menuitem', { name: 'Hide tab bar' })).toBeNull()
      expect(mainTabStrip()).toBeUndefined()
    }
  )

  it('omits Hide tab bar in Classic when workspace is the lone pane', async () => {
    $shellChoice.set(false)
    $layoutTree.set(group(['workspace'], { active: 'workspace', id: 'main' }))

    renderMainTabMenu()
    await openMenu()

    expect(screen.queryByRole('menuitem', { name: 'Hide tab bar' })).toBeNull()
    expect(mainTabStrip()).toBeUndefined()
  })

  it('omits Hide tab bar in Classic when the only sibling pane is hidden', async () => {
    $shellChoice.set(false)
    $layoutTree.set(group(['workspace', 'session-tile:s2'], { active: 'workspace', id: 'main' }))
    $hiddenTreePanes.set(new Set(['session-tile:s2']))

    renderMainTabMenu()
    await openMenu()

    expect(screen.queryByRole('menuitem', { name: 'Hide tab bar' })).toBeNull()
    expect(mainTabStrip()).toBeUndefined()
  })

  it('offers Hide tab bar in Classic with two shown panes and sets tabStrip to never', async () => {
    $shellChoice.set(false)
    $layoutTree.set(group(['workspace', 'session-tile:s2'], { active: 'workspace', id: 'main' }))

    renderMainTabMenu()
    await openMenu()

    fireEvent.click(screen.getByRole('menuitem', { name: 'Hide tab bar' }))
    expect(mainTabStrip()).toBe('never')
  })

  it('tracks live pane visibility and shell flips without changing the selected session', async () => {
    $shellChoice.set(false)
    $layoutTree.set(group(['workspace', 'session-tile:s2'], { active: 'workspace', id: 'main' }))

    renderMainTabMenu()

    await openMenu()
    expect(screen.getByRole('menuitem', { name: 'Hide tab bar' })).toBeTruthy()
    closeMenu()

    act(() => $hiddenTreePanes.set(new Set(['session-tile:s2'])))
    await openMenu()
    expect(screen.queryByRole('menuitem', { name: 'Hide tab bar' })).toBeNull()
    closeMenu()

    act(() => $hiddenTreePanes.set(new Set()))
    await openMenu()
    expect(screen.getByRole('menuitem', { name: 'Hide tab bar' })).toBeTruthy()
    closeMenu()

    // Flipping $shellChoice swaps modeLayout's tree slot, so seed the Portal tree explicitly.
    act(() => {
      $shellChoice.set(true)
      $layoutTree.set(group(['workspace', 'session-tile:s2'], { active: 'workspace', id: 'main' }))
    })
    await openMenu()
    expect(findGroupOfPane($layoutTree.get()!, 'workspace')?.panes).toEqual(['workspace', 'session-tile:s2'])
    expect(screen.queryByRole('menuitem', { name: 'Hide tab bar' })).toBeNull()
    closeMenu()

    act(() => {
      $shellChoice.set(false)
      $layoutTree.set(group(['workspace', 'session-tile:s2'], { active: 'workspace', id: 'main' }))
    })
    await openMenu()
    expect(screen.getByRole('menuitem', { name: 'Hide tab bar' })).toBeTruthy()
  })

  it('keeps Hide tab bar available in Portal when a non-conversation tool tab is active in the main chat row', async () => {
    $shellChoice.set(true)
    setInterfaceMode('advanced')
    $layoutTree.set(group(['workspace', 'files'], { active: 'files', id: 'main' }))

    renderMainTabMenu()
    await openMenu()

    fireEvent.click(screen.getByRole('menuitem', { name: 'Hide tab bar' }))
    expect(mainTabStrip()).toBe('never')
  })
})
