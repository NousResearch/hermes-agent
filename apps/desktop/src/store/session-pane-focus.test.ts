// @vitest-environment jsdom
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'

import { registerFloatingComposer } from '@/app/chat/composer/floating-target'
import { getActiveComposer } from '@/app/chat/composer/focus'
import { paneMirror } from '@/app/chat/pane-mirror'
import { openProvisionalChat } from '@/app/chat/sidebar/provisional-chats'
import { openSession } from '@/app/open-session'
import { sessionRoute } from '@/app/routes'
import * as model from '@/components/pane-shell/tree/model'
import * as tree from '@/components/pane-shell/tree/store'
import { registry } from '@/contrib/registry'
import { createClientSessionState } from '@/lib/chat-runtime'
import { applyDesktopOverlay } from '@/store/profile-share'
import * as session from '@/store/session'
import { $focusedStoredSessionId } from '@/store/session-focus'
import * as states from '@/store/session-states'
import { rememberSessionTileStack } from '@/store/session-states/chat-splits'
import { $shellChoice } from '@/store/shell-variant'

// These app-lifetime watchers have no unsubscribe API. Install them once in
// Vitest's isolated file graph, not once per case (which accumulates listeners).
beforeAll(() => {
  const disposeWorkspace = registry.register({
    area: 'panes',
    data: { placement: 'main', uncloseable: true },
    id: 'workspace',
    render: () => null,
    title: 'Chat'
  })

  tree.watchContributedPanes()
  paneMirror({
    source: states.$sessionTiles,
    key: tile => tile.storedSessionId,
    prefix: 'session-tile',
    dir: tile => tile.dir,
    anchor: tile => tile.anchor,
    before: tile => tile.before,
    minWidth: '20rem',
    title: id => id,
    render: () => null,
    close: states.closeSessionTile
  })()

  return disposeWorkspace
})

function resetState() {
  // Empty the source while the mirror is live so it also disposes its pane.
  states.$sessionTiles.get().forEach(tile => states.discardSessionTile(tile.storedSessionId))
  $shellChoice.set(null)
  tree.$layoutTree.set(null)
  tree.$activeTreeGroup.set(null)
  tree.$activePresetId.set('default')
  session.$selectedStoredSessionId.set(null)
  session.$lastReadAtBySessionId.set({})
  window.localStorage.clear()
}

describe('Portal sidebar session targeting', () => {
  const navigate = vi.fn()
  const pane = (id: string) => `session-tile:${id}`
  const groupOf = (id: string) => model.findGroupOfPane(tree.$layoutTree.get()!, pane(id))!

  beforeEach(() => {
    resetState()
    navigate.mockClear()
    $shellChoice.set(true)
    tree.declareDefaultTree(
      model.split('row', [model.group(['sessions'], { id: 'sidebar' }), model.group(['workspace'], { id: 'main' })])
    )
    session.$selectedStoredSessionId.set('primary')
    states.openSessionTile('middle', 'right', 'workspace')
    states.openSessionTile('right', 'right', pane('middle'))
  })

  afterEach(resetState)

  it('hands the keyboard to the chat it brings to the front, unless the user has moved on', () => {
    const editors: Record<string, HTMLElement> = {}

    const mount = (target: string, groupId: string) => {
      const host = document.createElement('div')
      host.dataset.composerOwner = target
      const editor = document.createElement('div')
      editor.dataset.slot = 'composer-rich-input'
      editor.tabIndex = -1
      host.append(editor)
      document.body.append(host)
      editors[target] = editor

      return registerFloatingComposer(target, { groupId, target })
    }

    const row = document.body.appendChild(document.createElement('button'))
    const dispose = [mount('main', 'main'), mount('tile:middle', groupOf('middle').id)]

    const type = (target: string) => {
      expect(getActiveComposer('focus')).toBe(target)
      expect(document.activeElement).toBe(editors[target])
    }

    editors.main.focus()
    row.focus()
    openSession('middle', navigate, 'sidebar')
    type('tile:middle')

    row.focus()
    openSession('primary', navigate, 'sidebar')
    type('main')

    // Behind another tab its composer reaches the screen a moment later.
    row.focus()
    openSession('right', navigate, 'sidebar')
    dispose.push(mount('tile:right', groupOf('right').id))
    type('tile:right')

    // An Untitled chat's row does not go through openSession.
    row.focus()
    openProvisionalChat('middle')
    type('tile:middle')

    // From the terminal the pane changes and the caret stays.
    const terminal = document.body.appendChild(document.createElement('textarea'))
    terminal.focus()
    openSession('primary', navigate, 'sidebar')
    expect(getActiveComposer('focus')).toBe('main')
    expect(document.activeElement).toBe(terminal)

    // Late again, but by now the user is in a Settings field, then in the terminal.
    for (const field of [document.createElement('input'), document.createElement('textarea')]) {
      document.body.append(field)
      dispose.pop()!()
      row.focus()
      openSession('right', navigate, 'sidebar')
      field.focus()
      dispose.push(mount('tile:right', groupOf('right').id))
      expect(document.activeElement).toBe(field)
    }

    dispose.forEach(off => off())
    document.body.innerHTML = ''
  })

  it('replaces the targeted slot repeatedly, including a third pane, without rerouting main', () => {
    const middle = groupOf('middle').id
    const right = groupOf('right').id
    const ownerRoute = { connectionId: 'other-host', profile: 'writer' }
    states.openSessionTile('sibling', 'center', pane('middle'))
    tree.noteActiveTreeGroup(middle)
    tree.noteActiveTreeGroup('sidebar')
    openSession('first', navigate, 'sidebar', { ownerRoute, workspaceMode: 'sessions' })

    expect(groupOf('first')).toMatchObject({
      active: pane('first'),
      id: middle,
      panes: [pane('first'), pane('sibling')]
    })
    expect(states.sessionTileOwnerRoute('first')).toEqual(ownerRoute)
    expect(groupOf('right').active).toBe(pane('right'))
    expect($focusedStoredSessionId.get()).toBe('first')

    tree.noteActiveTreeGroup('sidebar')
    openSession('second', navigate, 'sidebar')
    expect(groupOf('second')).toMatchObject({ id: middle, panes: [pane('second'), pane('sibling')] })
    expect(states.sessionTileOwnerRoute('second')).toBeUndefined()
    expect(states.$sessionTiles.get().find(tile => tile.storedSessionId === 'right')?.anchor).toBe(pane('second'))

    tree.noteActiveTreeGroup(right)
    tree.noteActiveTreeGroup('sidebar')
    openSession('third', navigate, 'sidebar')
    expect(groupOf('third')).toMatchObject({ active: pane('third'), id: right, panes: [pane('third')] })
    expect(groupOf('second').active).toBe(pane('second'))
    expect(session.$selectedStoredSessionId.get()).toBe('primary')
    expect($focusedStoredSessionId.get()).toBe('third')
    expect(navigate).not.toHaveBeenCalledWith(sessionRoute('third'))
  })

  it.each([true, false])('keeps a running chat or unsent draft alongside the new chat (busy=%s)', busy => {
    states.patchSessionTile('right', { runtimeId: 'working' })
    states.$sessionStates.set({ working: { ...createClientSessionState('right'), busy } })
    tree.noteActiveTreeGroup(groupOf('right').id)
    tree.noteActiveTreeGroup('sidebar')
    openSession('other', navigate, 'sidebar')

    expect(groupOf('right')).toMatchObject({ active: pane('other'), panes: [pane('other'), pane('right')] })
    expect(states.$sessionStates.get().working?.storedSessionId).toBe('right')
  })

  it('jumps to an existing chat before choosing the next target, including main', () => {
    tree.noteActiveTreeGroup(groupOf('right').id)
    tree.noteActiveTreeGroup('sidebar')
    openSession('middle', navigate, 'sidebar')
    expect($focusedStoredSessionId.get()).toBe('middle')
    expect(groupOf('right').panes).toEqual([pane('right')])

    tree.noteActiveTreeGroup('sidebar')
    openSession('primary', navigate, 'sidebar')
    expect($focusedStoredSessionId.get()).toBe('primary')
    tree.noteActiveTreeGroup('sidebar')
    openSession('fresh', navigate, 'sidebar')
    expect(navigate).toHaveBeenCalledWith(sessionRoute('fresh'))
  })

  it('keeps non-sidebar opens and classic on the main route', () => {
    tree.noteActiveTreeGroup(groupOf('right').id)
    openSession('other', navigate, 'in-place')
    expect(navigate).toHaveBeenCalledWith(sessionRoute('other'))

    $shellChoice.set(false)
    openSession('classic', navigate, 'sidebar')
    expect(navigate).toHaveBeenCalledWith(sessionRoute('classic'))
    expect(groupOf('right').panes).toEqual([pane('right')])
  })

  it('replaces the focused stacked tab in a single chat pane and leaves main alone', () => {
    states.closeSessionTile('right')
    tree.moveTreePane(pane('middle'), { groupId: 'main', pos: 'center' })
    tree.noteActiveTreeGroup('main')
    tree.noteActiveTreeGroup('sidebar')
    openSession('fresh', navigate, 'sidebar')

    expect(navigate).not.toHaveBeenCalledWith(sessionRoute('fresh'))
    expect(session.$selectedStoredSessionId.get()).toBe('primary')
    expect(groupOf('fresh')).toMatchObject({ active: pane('fresh'), id: 'main', panes: ['workspace', pane('fresh')] })
    expect(states.$sessionTiles.get().map(tile => tile.storedSessionId)).toEqual(['fresh'])
    expect($focusedStoredSessionId.get()).toBe('fresh')
  })

  it('keeps a running stacked tab in a single chat pane and opens the chat beside it', () => {
    states.closeSessionTile('right')
    tree.moveTreePane(pane('middle'), { groupId: 'main', pos: 'center' })
    states.patchSessionTile('middle', { runtimeId: 'working' })
    states.$sessionStates.set({ working: { ...createClientSessionState('middle'), busy: true } })
    tree.noteActiveTreeGroup('main')
    tree.noteActiveTreeGroup('sidebar')
    openSession('fresh', navigate, 'sidebar')

    expect(navigate).not.toHaveBeenCalledWith(sessionRoute('fresh'))
    expect(groupOf('fresh')).toMatchObject({
      active: pane('fresh'),
      panes: ['workspace', pane('fresh'), pane('middle')]
    })
  })

  it('still loads into main when main is the focused tab of a single chat pane', () => {
    states.closeSessionTile('right')
    tree.moveTreePane(pane('middle'), { groupId: 'main', pos: 'center' })
    states.focusOpenSession('primary', { workspaceMode: 'sessions' })
    tree.noteActiveTreeGroup('main')
    tree.noteActiveTreeGroup('sidebar')
    openSession('fresh', navigate, 'sidebar')

    expect(navigate).toHaveBeenCalledWith(sessionRoute('fresh'))
    expect(groupOf('middle').panes).toEqual(['workspace', pane('middle')])
  })

  it('breaks dock-anchor cycles when closing a split into a non-workspace group', () => {
    // `right` is anchored to `middle`, and `middle` is anchored to `workspace`.
    // Merging `middle` into `right`'s non-workspace group leaves `right` as the active anchor:
    // it must inherit `middle`'s external anchor ('workspace') instead of pointing back at `middle`.
    tree.moveTreePane(pane('middle'), { groupId: groupOf('right').id, pos: 'center' })
    rememberSessionTileStack(pane('right'))

    const saved = states.$sessionTiles.get()
    const middleTile = saved.find(tile => tile.storedSessionId === 'middle')
    const rightTile = saved.find(tile => tile.storedSessionId === 'right')
    expect(middleTile?.anchor).toBe(pane('right'))
    expect(middleTile?.dir).toBe('center')
    expect(rightTile?.anchor).toBe('workspace')
    expect(rightTile?.before).toBeUndefined()
  })
})

function setup() {
  tree.declareDefaultTree(model.group(['workspace'], { active: 'workspace', id: 'main' }))
  session.$selectedStoredSessionId.set('previous-chat')

  const scope = {
    ownerRoute: { connectionId: 'remote-a', mode: 'remote' as const, profile: 'writer' },
    workspaceMode: 'bots' as const,
    workspaceOwnerKey: 'remote-a::writer',
    workspaceTabTitle: 'Bot Chat'
  }

  states.openSessionTile('canonical-chat', 'center', 'workspace', undefined, scope)

  return { model, scope, session, states, tree }
}

describe('focusing a saved Bot Chat requires a visible pane', () => {
  let ctx: ReturnType<typeof setup>
  const paneId = 'session-tile:canonical-chat'

  beforeEach(() => {
    resetState()
    ctx = setup()
    expect(model.findGroupOfPane(tree.$layoutTree.get()!, 'workspace')?.id).toBe('main')
    expect(states.$sessionTiles.get().map(tile => tile.storedSessionId)).toEqual(['canonical-chat'])
  })

  afterEach(resetState)

  it('re-adopts a saved tab after a profile overlay replaces the layout', () => {
    const { model, scope, states, tree } = ctx
    const saved = states.$sessionTiles.get()
    applyDesktopOverlay('imported-profile', {
      version: 1,
      layoutTree: model.group(['workspace'], { active: 'workspace', id: 'imported-main' })
    })
    expect(model.findGroupOfPane(tree.$layoutTree.get()!, paneId)).toBeNull()

    expect(states.focusWorkspaceOwnerSessionTile(scope.workspaceOwnerKey, undefined, ['canonical-chat'])).toBe(
      'canonical-chat'
    )
    expect(tree.isPaneVisible(paneId)).toBe(true)
    expect(tree.$activeTreeGroup.get()).toBe('imported-main')
    expect(states.$sessionTiles.get()).toEqual(saved)
    expect(states.sessionTileOwnerRoute('canonical-chat')).toEqual(scope.ownerRoute)
  })

  it('reports a miss through both helpers if the layout cannot place the saved tab', () => {
    const { scope, session, states, tree } = ctx
    tree.$layoutTree.set(null)

    expect(states.focusOpenSession('canonical-chat', scope)).toBeNull()
    expect(states.focusWorkspaceOwnerSessionTile(scope.workspaceOwnerKey, undefined, ['canonical-chat'])).toBeNull()
    expect(session.$selectedStoredSessionId.get()).toBe('previous-chat')
    expect(states.$sessionTiles.get().map(tile => tile.storedSessionId)).toEqual(['canonical-chat'])
  })
})
