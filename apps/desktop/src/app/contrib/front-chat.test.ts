// @vitest-environment jsdom
import { beforeEach, expect, it, vi } from 'vitest'

import { $activeTerminal, $terminals, createTerminal } from '@/app/right-sidebar/terminal/terminals'
import { group } from '@/components/pane-shell/tree/model'
import { $layoutTree, noteActiveTreeGroup } from '@/components/pane-shell/tree/store'
import { activateTreeTabSlot, cycleTreeTabInFocusedZone } from '@/components/pane-shell/tree/tab-zone-target'
import { registry } from '@/contrib/registry'
import { createClientSessionState } from '@/lib/chat-runtime'
import { $activeSessionId, $currentCwd, $selectedStoredSessionId, setWorkspaceCwdOwner } from '@/store/session'
import { $focusedStoredSessionId } from '@/store/session-focus'
import { $sessionTiles, publishSessionState } from '@/store/session-states'

import { archiveSessionActions } from './archive-session-actions'
import { submitToFrontChat } from './front-chat'

const TILE = 'session-tile:second'

// Chat `first` is in the first tab (folder /first), chat `second` in a second tab (folder /second).
const front = (pane: string) => {
  $layoutTree.set(group(['workspace', TILE], { active: pane, id: 'main' }))
  noteActiveTreeGroup('main')
}

beforeEach(() => {
  $terminals.set([])
  $selectedStoredSessionId.set('first')
  $activeSessionId.set('rt-first')
  $currentCwd.set('/first')
  setWorkspaceCwdOwner('first')
  $sessionTiles.set([{ runtimeId: 'rt-second', storedSessionId: 'second' }])
  publishSessionState('rt-second', { ...createClientSessionState('second'), cwd: '/second' })
})

it('a prompt typed outside the chats goes to the tab in front, without the first tab’s staged files', async () => {
  const submitText = vi.fn(async () => true)
  const submit = submitToFrontChat(submitText)

  front(TILE)
  await submit('hi')
  expect(submitText).toHaveBeenLastCalledWith('hi', {
    attachments: [],
    sessionId: 'rt-second',
    storedSessionId: 'second'
  })

  front('workspace')
  await submit('hi')
  expect(submitText).toHaveBeenLastCalledWith('hi', undefined)
})

it('a new terminal, the terminal tab shown and the archive shortcut follow the tab in front', () => {
  const archive = vi.fn()
  const { archiveSelectedSession } = archiveSessionActions(archive, vi.fn())

  for (const [pane, chat] of [
    [TILE, 'second'],
    ['workspace', 'first']
  ]) {
    front(pane)
    createTerminal()
    expect($activeTerminal.get()?.cwd).toBe(`/${chat}`)
    archiveSelectedSession()
    expect(archive).toHaveBeenLastCalledWith(chat)
  }

  front(TILE)
  expect($activeTerminal.get()?.cwd).toBe('/second')
})

it('the chat in front is the tab on screen after a keyboard tab switch or a reload, with nothing clicked', () => {
  for (const id of ['workspace', TILE]) {
    registry.register({ area: 'panes', data: { placement: 'main' }, id, render: () => null, title: id })
  }

  for (const toSecond of [
    () => cycleTreeTabInFocusedZone(1),
    () => cycleTreeTabInFocusedZone(-1),
    () => activateTreeTabSlot(2),
    () => $layoutTree.set(group(['workspace', TILE], { active: TILE, id: 'main' })) // the layout a reload restores
  ]) {
    front('workspace')
    noteActiveTreeGroup(null) // what a chat-list click, and a fresh window, leave behind
    expect($focusedStoredSessionId.get()).toBe('first')

    toSecond()
    expect($focusedStoredSessionId.get()).toBe('second')
  }
})
